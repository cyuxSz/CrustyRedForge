#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use redforge_core::adapters::adapter_for;
use redforge_core::arena::{ArenaConfig, ArenaReport, save_arena_json, save_arena_markdown};
use redforge_core::compiler::{
    ToolchainStatus, clean_workspace, compile_candidate_with_toolchain, lock_workspace,
};
use redforge_core::contract::{Backend, Language, SecurityProfile, validate_source};
use redforge_core::corpus::{Corpus, CorpusConfig, CorpusProfile};
use redforge_core::defaults;
use redforge_core::duel::DuelGround;
use redforge_core::installer;
use redforge_core::oracle::{BaselineOracle, ScoreWeights, sha256_hex};
use redforge_core::sandbox::sandbox_status;
#[cfg(feature = "ai")]
use redforge_evolve::ai_client::AiConfig;
#[cfg(feature = "ai")]
use redforge_evolve::loop_engine::{
    LoopConfig, LoopStatus, OutputLanguage, ProgressEvent, run_evolution_with_policy,
    save_outcome_json,
};
#[cfg(feature = "ai")]
use redforge_evolve::mcp::run_mcp_stdio_server;
#[cfg(feature = "ai")]
use redforge_evolve::memory::EvolutionaryMemory;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
#[cfg(feature = "ai")]
use std::sync::Arc;
#[cfg(feature = "ai")]
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Parser)]
#[command(
    name = "redforge",
    version = env!("CARGO_PKG_VERSION"),
    about = "Evolutionary multi-language (Rust/Blood/Zig/C/C++/Rattle/Go) superoptimization harness with bit-exact verification"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Detect Rust, Forge, Blood, Zig, Clang/GCC, Rattle, perf, GNU time, and Windows RSS support
    Doctor,
    /// List the languages the forge can use, which compilers are installed and how to get the rest
    Modules,
    /// Install the compilers of the languages you choose, from their official source and after asking
    Setup {
        /// Languages or toolchains, for example `zig blood`
        #[arg(required = true)]
        names: Vec<String>,
        /// Install without asking (required when nobody can answer, for example in CI)
        #[arg(long)]
        yes: bool,
    },
    /// Run the evolutionary cross-language verification and optimization loop
    #[cfg(feature = "ai")]
    Evolve {
        #[arg(long)]
        target: PathBuf,
        #[arg(long, default_value = "kernel")]
        name: String,
        #[arg(long, value_parser = parse_language)]
        lang: Option<Language>,
        /// Comma-separated exploration languages (e.g. `rust,blood,zig,c`); defaults to available `rust,blood`
        #[arg(long, value_parser = parse_lang_csv)]
        explore: Option<Languages>,
        #[arg(long, alias = "workspace", default_value = ".redforge_tmp")]
        workdir: PathBuf,
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
        #[arg(long, default_value_t = defaults::GENERATIONS)]
        generations: u32,
        #[arg(long, default_value_t = defaults::BEAM_WIDTH)]
        beam_width: usize,
        #[arg(long, default_value_t = defaults::MAX_REPAIRS)]
        max_repairs: u32,
        #[arg(long, default_value_t = defaults::BENCH_RUNS)]
        bench_runs: usize,
        #[arg(long, default_value_t = defaults::BENCH_SCALE)]
        bench_scale: usize,
        /// Relentless optimization mode: raises patience (8), lowers convergence delta (0.25), and runs up to max(generations, 25) rounds until convergence or Ctrl+C
        #[arg(long)]
        persistent: bool,
        /// Security profile: `strict` (default, #![forbid(unsafe_code)] + ASan/UBSan/ReleaseSafe Gate 1) or `relaxed` (permits unsafe/SIMD max-perf while keeping Gate 1 bit-exact SHA-256)
        #[arg(long, default_value = "strict", value_parser = parse_security_profile)]
        security_profile: SecurityProfile,
        /// Target final output language after intermediate exploration: `auto` (default), `rust`, `blood`, `zig`, `c`, `cpp`, `rattle`, or `go`
        #[arg(long, default_value = "auto", value_parser = parse_output_language)]
        output_lang: OutputLanguage,
        /// Adversarial corpus profile: `standard` (default), `security` (Unicode/bidi/ANSI/paths/sparse-ID), or `stress` (adds 32 KiB streaming probe)
        #[arg(long, default_value = "standard", value_parser = parse_corpus_profile)]
        corpus_profile: CorpusProfile,
        /// Rolling GC window: automatically reclaim candidate build artifacts older than N generations behind (default: 2; original baseline is never touched)
        #[arg(long, default_value_t = defaults::KEEP_GENERATIONS)]
        keep_gens: u32,
        #[arg(long, default_value_t = defaults::TIMEOUT_MS)]
        timeout_ms: u64,
        #[arg(long)]
        corpus_dir: Option<PathBuf>,
        #[arg(long)]
        candidates_file: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        /// Allow trusted model or batch code to run without bubblewrap.
        #[arg(long)]
        allow_unsandboxed: bool,
        #[arg(long)]
        report_json: Option<PathBuf>,
        #[arg(long)]
        export_champion: Option<PathBuf>,
    },
    /// Compare multiple languages (Rust, Blood, Zig, C, C++, Rattle) head-to-head against one immutable SHA-256 oracle
    Arena {
        #[arg(long)]
        target: PathBuf,
        #[arg(long, default_value = "arena_kernel")]
        name: String,
        /// Comma-separated languages to benchmark (default: `rust,blood,zig,c`)
        #[arg(long, default_value = "rust,blood,zig,c", value_parser = parse_lang_csv)]
        langs: Languages,
        /// Explicit candidate source files: `<path>`, `<lang>:<path>`, or `<lang>:<backend>:<path>` (repeatable)
        #[arg(long = "entry", value_parser = parse_arena_entry)]
        entries: Vec<ArenaSource>,
        #[arg(long, default_value = "strict", value_parser = parse_security_profile)]
        security_profile: SecurityProfile,
        #[arg(long, default_value = "standard", value_parser = parse_corpus_profile)]
        corpus_profile: CorpusProfile,
        #[arg(long)]
        corpus_dir: Option<PathBuf>,
        #[arg(long, default_value_t = defaults::BENCH_RUNS)]
        bench_runs: usize,
        #[arg(long, default_value_t = defaults::BENCH_SCALE)]
        bench_scale: usize,
        #[arg(long, default_value_t = defaults::MAX_REPAIRS)]
        max_repairs: u32,
        #[arg(long, default_value_t = defaults::TIMEOUT_MS)]
        timeout_ms: u64,
        #[arg(long)]
        candidates_file: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        /// Allow trusted model or batch code to run without bubblewrap.
        #[arg(long)]
        allow_unsandboxed: bool,
        /// Exit with an error unless every entry compiles, runs and matches the oracle (for CI)
        #[arg(long)]
        require_all: bool,
        #[arg(long, alias = "workspace", default_value = ".redforge_arena_tmp")]
        workdir: PathBuf,
        #[arg(long)]
        report_json: Option<PathBuf>,
        #[arg(long)]
        report_md: Option<PathBuf>,
    },
    /// Evaluate a single candidate file bit-for-bit against a baseline file (supports Rust, Blood, Zig, C, C++, Rattle)
    Evaluate {
        #[arg(long)]
        baseline: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, alias = "workspace", default_value = ".redforge_eval_tmp")]
        workdir: PathBuf,
        #[arg(long, default_value_t = defaults::BENCH_RUNS)]
        bench_runs: usize,
        #[arg(long, default_value_t = defaults::BENCH_SCALE)]
        bench_scale: usize,
        #[arg(long, default_value = "strict", value_parser = parse_security_profile)]
        security_profile: SecurityProfile,
        #[arg(long, default_value = "standard", value_parser = parse_corpus_profile)]
        corpus_profile: CorpusProfile,
        #[arg(long)]
        corpus_dir: Option<PathBuf>,
    },
    /// Gate 2.5: automated Rust compiler flag & PGO recompilation sweep (`target-cpu=native`, `lto=fat`, PGO) with SHA-256 verification
    Sweep {
        #[arg(long)]
        target: PathBuf,
        #[arg(long, default_value = "gate25_target")]
        name: String,
        #[arg(long, default_value = "strict", value_parser = parse_security_profile)]
        security_profile: SecurityProfile,
        #[arg(long, default_value = "standard", value_parser = parse_corpus_profile)]
        corpus_profile: CorpusProfile,
        #[arg(long)]
        corpus_dir: Option<PathBuf>,
        #[arg(long, default_value_t = defaults::BENCH_RUNS)]
        bench_runs: usize,
        #[arg(long, default_value_t = defaults::BENCH_SCALE)]
        bench_scale: usize,
        #[arg(long, default_value_t = defaults::TIMEOUT_MS)]
        timeout_ms: u64,
        /// Skip 2-stage Profile-Guided Optimization even if `llvm-profdata` is installed
        #[arg(long)]
        no_pgo: bool,
        /// Exit with an error if any permutation fails or is skipped (for CI)
        #[arg(long)]
        require_all: bool,
        #[arg(long, alias = "workspace", default_value = ".redforge_sweep_tmp")]
        workdir: PathBuf,
        #[arg(long)]
        report_json: Option<PathBuf>,
        #[arg(long)]
        report_md: Option<PathBuf>,
    },
    /// Experimental: verify and time faster versions of a web function that stay readable JavaScript
    #[cfg(feature = "js")]
    Js {
        /// File whose default export is the function as it is today
        #[arg(long)]
        original: PathBuf,
        /// Faster version of the same function (repeatable)
        #[arg(long = "candidate", required = true)]
        candidates: Vec<PathBuf>,
        /// JSON file with the arguments of each call
        #[arg(long)]
        cases: PathBuf,
        /// Pairs of processes to time
        #[arg(long, default_value_t = defaults::JS_ROUNDS)]
        rounds: usize,
        #[arg(long, default_value_t = defaults::JS_TIMEOUT_MS)]
        timeout_ms: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        report_json: Option<PathBuf>,
        /// Exit with an error unless every candidate is verified (for CI)
        #[arg(long)]
        require_all: bool,
    },
    /// Safely clean temporary build directories & stale .shared_target artifacts without touching user source files or SQLite memory
    Clean {
        #[arg(long, alias = "workspace", default_value = ".redforge_tmp")]
        workdir: PathBuf,
        /// Keep compiled dependency cache inside .shared_target (only sweep ephemeral candidate binaries)
        #[arg(long)]
        keep_shared_cache: bool,
    },
    /// Ingest PR / CodeRabbit review comments (JSON file or GitHub PR via `gh`) into SQLite memory across 12 security/systems categories
    #[cfg(feature = "ai")]
    IngestReviews {
        /// Local JSON file containing PR / CodeRabbit review comments
        #[arg(long)]
        file: Option<PathBuf>,
        /// GitHub repository in `owner/repo` format (used with `--pr`)
        #[arg(long)]
        repo: Option<String>,
        /// GitHub Pull Request number to fetch review comments from via `gh api`
        #[arg(long)]
        pr: Option<u64>,
        #[arg(long, default_value = "global")]
        target: String,
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
        /// Preserve raw excerpts instead of stripping URLs and file paths
        #[arg(long)]
        no_anonymize: bool,
    },
    /// Inspect verified optimization rules and dead ends stored in SQLite memory
    #[cfg(feature = "ai")]
    Memory {
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Start MCP (Model Context Protocol) JSON-RPC stdio server for Antigravity / IDE agents
    #[cfg(feature = "ai")]
    Mcp {
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
    },
}

fn parse_security_profile(s: &str) -> Result<SecurityProfile, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "strict" => Ok(SecurityProfile::Strict),
        "relaxed" | "unsafe" | "max-perf" => Ok(SecurityProfile::Relaxed),
        _ => Err(format!(
            "unknown security profile `{s}`, expected strict or relaxed"
        )),
    }
}

fn parse_corpus_profile(s: &str) -> Result<CorpusProfile, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "standard" => Ok(CorpusProfile::Standard),
        "security" | "sec" => Ok(CorpusProfile::Security),
        "stress" | "dos" => Ok(CorpusProfile::Stress),
        _ => Err(format!(
            "unknown corpus profile `{s}`, expected standard, security or stress"
        )),
    }
}

fn language_names() -> String {
    Language::all()
        .iter()
        .map(Language::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_language(s: &str) -> Result<Language, String> {
    Language::from_str_opt(s).ok_or_else(|| {
        format!(
            "unknown language `{s}`, expected one of {}",
            language_names()
        )
    })
}

#[cfg(feature = "ai")]
fn parse_output_language(s: &str) -> Result<OutputLanguage, String> {
    OutputLanguage::from_str_opt(s).ok_or_else(|| {
        format!(
            "unknown output language `{s}`, expected one of auto, {}",
            language_names()
        )
    })
}

fn parse_backend(s: &str, lang: Language) -> Result<Backend, String> {
    Backend::from_str_opt(s)
        .filter(|b| b.is_compatible_with(lang))
        .ok_or_else(|| {
            let valid = Backend::all()
                .iter()
                .filter(|b| b.is_compatible_with(lang))
                .map(Backend::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "invalid backend `{s}` for {}, expected one of {valid}",
                lang.as_str()
            )
        })
}

#[derive(Clone)]
struct Languages(Vec<Language>);

fn parse_lang_csv(csv: &str) -> Result<Languages, String> {
    let mut out = Vec::new();
    for part in csv.split(',') {
        let lang = parse_language(part)?;
        if !out.contains(&lang) {
            out.push(lang);
        }
    }
    Ok(Languages(out))
}

type ArenaSource = (Language, Option<Backend>, PathBuf);

// A drive letter takes precedence over a language or backend prefix on every host.
fn entry_prefix(spec: &str) -> Option<(&str, &str)> {
    if matches!(spec.as_bytes(), [drive, b':', b'\\' | b'/', ..] if drive.is_ascii_alphabetic()) {
        return None;
    }
    spec.split_once(':')
}

fn parse_arena_entry(spec: &str) -> Result<ArenaSource, String> {
    let (lang, backend, path) = if let Some((name, rest)) = entry_prefix(spec) {
        let lang = parse_language(name)?;
        match entry_prefix(rest) {
            Some((backend, path)) => (lang, Some(parse_backend(backend, lang)?), path),
            None => (lang, None, rest),
        }
    } else {
        (Language::from_path(Path::new(spec)), None, spec)
    };
    if path.is_empty() {
        return Err("missing entry path".into());
    }
    Ok((lang, backend, PathBuf::from(path)))
}

#[cfg(feature = "ai")]
fn run_arena(
    cfg: &ArenaConfig,
    entries: &[(Language, Option<Backend>, PathBuf)],
    dry_run: bool,
    candidates_file: Option<PathBuf>,
    allow_unsandboxed: bool,
) -> Result<ArenaReport, String> {
    let ai_cfg = AiConfig::from_env(dry_run, candidates_file);
    redforge_evolve::arena::run_arena_with_policy(cfg, &ai_cfg, entries, allow_unsandboxed)
}

#[cfg(not(feature = "ai"))]
fn run_arena(
    cfg: &ArenaConfig,
    entries: &[(Language, Option<Backend>, PathBuf)],
    dry_run: bool,
    candidates_file: Option<PathBuf>,
    allow_unsandboxed: bool,
) -> Result<ArenaReport, String> {
    if entries.is_empty() && candidates_file.is_none() && !dry_run {
        return Err(
            "this build has no `ai` module to write candidates: pass --entry or --candidates-file"
                .to_string(),
        );
    }
    redforge_core::arena::run_arena_with_policy(
        cfg,
        entries,
        if dry_run {
            None
        } else {
            candidates_file.as_deref()
        },
        None,
        allow_unsandboxed,
    )
}

fn list_modules() {
    let tc = ToolchainStatus::detect();
    for tool in installer::toolchains() {
        let state = match (tool.installed_version(&tc), tool.plan()) {
            (Some(version), _) => format!("installed: {version}"),
            (None, Ok(_)) => format!("missing: run `redforge setup {}`", tool.id),
            (None, Err(how)) => format!("missing: {how}"),
        };
        println!("{:<8} {:<40} {state}", tool.id, tool.needed_for);
    }
    let ai = if cfg!(feature = "ai") {
        "included in this build"
    } else {
        "not in this build (cargo feature `ai`)"
    };
    println!(
        "{:<8} {:<40} {ai}",
        "ai", "candidates written by a model, memory"
    );
    let js = if cfg!(feature = "js") {
        "included in this build, needs Node 22.13 or newer"
    } else {
        "not in this build (cargo feature `js`)"
    };
    println!(
        "{:<8} {:<40} {js}",
        "js", "experimental: readable JavaScript"
    );
}

/// Shows what would be installed, waits for a yes and installs it.
fn setup(names: &[String], yes: bool) -> Result<(), String> {
    let tc = ToolchainStatus::detect();
    let mut plans: Vec<installer::Plan> = Vec::new();
    for name in names {
        let tool = installer::find(name).ok_or_else(|| {
            format!("unknown language `{name}`; `redforge modules` lists the ones available")
        })?;
        if let Some(version) = tool.installed_version(&tc) {
            println!("{} is already installed: {version}", tool.id);
        } else if !plans.iter().any(|p| p.toolchain.id == tool.id) {
            plans.push(tool.plan()?);
        }
    }
    if plans.is_empty() {
        return Ok(());
    }
    for plan in &plans {
        println!("{}\n", plan.describe());
    }
    if !yes {
        if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
            return Err(
                "nothing was downloaded: nobody can answer here, so pass --yes to install"
                    .to_string(),
            );
        }
        print!("Download and install? [y/N] ");
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        let mut answer = String::new();
        std::io::stdin()
            .read_line(&mut answer)
            .map_err(|e| e.to_string())?;
        if !matches!(
            answer.trim().to_lowercase().as_str(),
            "y" | "yes" | "s" | "si" | "sí"
        ) {
            println!("Nothing was downloaded.");
            return Ok(());
        }
    }
    for plan in &plans {
        installer::install(plan).map_err(|e| format!("{}: {e}", plan.toolchain.name))?;
        println!("{} installed", plan.toolchain.name);
        let bin = plan.bin_dir();
        let in_path = std::env::var_os("PATH")
            .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir == bin));
        if !in_path {
            println!(
                "Add it to your PATH: export PATH=\"{}:$PATH\"",
                bin.display()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "js")]
fn compare_javascript(
    cfg: &redforge_lang_js::JsConfig,
    report_json: Option<&Path>,
    require_all: bool,
) -> Result<(), String> {
    let report = redforge_lang_js::run(cfg)?;
    if let Some(path) = report_json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())?;
    }
    println!("{}", report.to_markdown());
    if require_all {
        let failed: Vec<String> = report
            .entries
            .iter()
            .filter_map(|e| Some(format!("{}: {}", e.file, e.error.as_ref()?)))
            .collect();
        exit_if_unverified("js", &failed);
    }
    Ok(())
}

/// Says on stderr which of the chosen languages cannot run here and what installs them.
fn warn_about_missing_compilers(chosen: impl Iterator<Item = Language>) {
    let tc = ToolchainStatus::detect();
    let mut told: Vec<&str> = Vec::new();
    for lang in chosen {
        if adapter_for(lang).is_available(&tc) {
            continue;
        }
        let Some(tool) = installer::find(lang.as_str()) else {
            continue;
        };
        if told.contains(&tool.id) {
            continue;
        }
        told.push(tool.id);
        match tool.plan() {
            Ok(plan) => eprintln!(
                "[SETUP] {} is missing, so it will not run. `redforge setup {}` installs {} from {}",
                lang.as_str(),
                tool.id,
                tool.name,
                plan.url
            ),
            Err(how) => eprintln!(
                "[SETUP] {} is missing, so it will not run. {how}",
                lang.as_str()
            ),
        }
    }
}

/// Says on stderr when candidates will run with less isolation than the documentation promises.
fn warn_about_isolation() {
    if let Some(warning) = &sandbox_status().warning {
        eprintln!("[SANDBOX] {warning}");
    }
}

fn exit_if_unverified(what: &str, failures: &[String]) {
    if failures.is_empty() {
        return;
    }
    eprintln!(
        "REDFORGE {}: {} not verified",
        what.to_uppercase(),
        failures.len()
    );
    for failure in failures {
        eprintln!("- {failure}");
    }
    std::process::exit(1);
}

fn main() {
    if let Err(error) = run() {
        eprintln!("REDFORGE ERROR: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    #[cfg(feature = "ai")]
    let cancel_flag = Arc::new(AtomicBool::new(false));
    #[cfg(feature = "ai")]
    let graceful = matches!(&cli.cmd, Commands::Evolve { .. }).then(|| Arc::clone(&cancel_flag));
    ctrlc::set_handler(move || {
        #[cfg(feature = "ai")]
        if let Some(flag) = &graceful && !flag.swap(true, Ordering::SeqCst) {
            redforge_core::supervisor::interrupt_jobs();
            eprintln!("\n[REDFORGE] Stopping active jobs. Only confirmed improvements can be exported. Press Ctrl+C again to exit immediately.");
            return;
        }
        redforge_core::supervisor::interrupt_jobs();
        std::process::exit(130);
    }).expect("install Ctrl+C handler");
    match cli.cmd {
        Commands::Doctor => {
            let st = ToolchainStatus::detect();
            println!(
                "{}",
                serde_json::to_string_pretty(&st).map_err(|e| e.to_string())?
            );
        }
        Commands::Modules => list_modules(),
        Commands::Setup { names, yes } => {
            if let Err(e) = setup(&names, yes) {
                eprintln!("SETUP: {e}");
                std::process::exit(1);
            }
        }
        #[cfg(feature = "js")]
        Commands::Js {
            original,
            candidates,
            cases,
            rounds,
            timeout_ms,
            seed,
            report_json,
            require_all,
        } => {
            warn_about_isolation();
            let cfg = redforge_lang_js::JsConfig {
                original,
                candidates,
                cases,
                rounds,
                timeout_ms,
                seed,
            };
            if let Err(e) = compare_javascript(&cfg, report_json.as_deref(), require_all) {
                eprintln!("JS: {e}");
                std::process::exit(1);
            }
        }
        Commands::Clean {
            workdir,
            keep_shared_cache,
        } => {
            let rep = clean_workspace(&workdir, keep_shared_cache);
            if let Some(warning) = &rep.warning {
                return Err(format!("[CLEAN] {warning}"));
            }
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
        Commands::Arena {
            target,
            name,
            langs: Languages(languages),
            entries: source_entries,
            security_profile,
            corpus_profile,
            corpus_dir,
            bench_runs,
            bench_scale,
            max_repairs,
            timeout_ms,
            candidates_file,
            dry_run,
            allow_unsandboxed,
            require_all,
            workdir,
            report_json,
            report_md,
        } => {
            warn_about_isolation();
            let asks_for_languages =
                source_entries.is_empty() && candidates_file.is_none() && !dry_run;
            let baseline_language = Language::from_path(&target);
            warn_about_missing_compilers(
                std::iter::once(baseline_language)
                    .chain(source_entries.iter().map(|(lang, _, _)| *lang))
                    .chain(languages.iter().copied().filter(|_| asks_for_languages)),
            );
            let arena_cfg = ArenaConfig {
                target_name: name,
                baseline_language,
                baseline_source: target,
                languages,
                workspace_dir: workdir,
                security_profile,
                max_repair_attempts: max_repairs,
                warmup_runs: 1,
                bench_runs: bench_runs.max(1),
                bench_scale: bench_scale.max(1),
                timeout_ms,
                corpus: CorpusConfig {
                    custom_corpus_dir: corpus_dir,
                    profile: corpus_profile,
                    ..Default::default()
                },
                weights: ScoreWeights::default(),
            };
            match run_arena(
                &arena_cfg,
                &source_entries,
                dry_run,
                candidates_file,
                allow_unsandboxed,
            ) {
                Ok(report) => {
                    println!("{}", report.to_markdown());
                    if let Some(p) = report_json {
                        save_arena_json(&report, &p).map_err(|e| {
                            format!("failed writing arena JSON {}: {e}", p.display())
                        })?;
                    }
                    if let Some(p) = report_md {
                        save_arena_markdown(&report, &p).map_err(|e| {
                            format!("failed writing arena Markdown {}: {e}", p.display())
                        })?;
                    }
                    if require_all {
                        exit_if_unverified("arena", &report.failures());
                    }
                }
                Err(e) => {
                    eprintln!("REDFORGE ARENA ERROR: {e}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "ai")]
        Commands::Evolve {
            target,
            name,
            lang,
            explore,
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
            allow_unsandboxed,
            report_json,
            export_champion,
        } => {
            warn_about_isolation();
            let baseline_language = lang.unwrap_or_else(|| Language::from_path(&target));
            let explore_languages = explore.map(|langs| langs.0).unwrap_or_default();
            warn_about_missing_compilers(
                std::iter::once(baseline_language).chain(explore_languages.iter().copied()),
            );
            let corpus_cfg = CorpusConfig {
                custom_corpus_dir: corpus_dir,
                profile: corpus_profile,
                ..Default::default()
            };

            let cfg = LoopConfig {
                target_name: name,
                baseline_source: target,
                baseline_language,
                explore_languages,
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
                security_profile,
                output_language: output_lang,
                gc_keep_window: keep_gens,
                timeout_ms,
                corpus: corpus_cfg,
                weights: ScoreWeights::default(),
            };
            let ai_cfg = AiConfig::from_env(dry_run, candidates_file);
            let res = run_evolution_with_policy(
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
                            .filter(|&rss| rss > 0)
                            .map_or_else(|| "unavailable".into(), |rss| format!("{rss}KB"));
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
                            "  {} [{}/{} · {}] {:<28} | {:<12} | repairs={} | score={:+.1} | {:.3}ms | {} RSS{}",
                            c.proposal.id,
                            c.proposal.language.as_str(),
                            c.compiler_used,
                            c.safety_guarantee,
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
                            println!("    └─ [RSS] {rss_warn}");
                        }
                        if let Some(hex) = &c.report.gate1.shrunk_counterexample_hex {
                            println!("    └─ shrunk counterexample hex: {hex}");
                        }
                    }
                    _ => {}
                },
                allow_unsandboxed,
            );

            match res {
                Ok(outcome) => {
                    match outcome.status {
                        LoopStatus::Completed => println!("[REDFORGE] Completed."),
                        LoopStatus::NoImprovement => {
                            println!("[REDFORGE] No confirmed improvement.")
                        }
                        LoopStatus::OutputLanguageNotMet => println!(
                            "[REDFORGE] No verified result in requested language {}.",
                            output_lang.as_str()
                        ),
                        LoopStatus::Cancelled => println!("[REDFORGE] Cancelled."),
                    }
                    if outcome.best_source_code.is_none() {
                        println!("[REDFORGE] No champion to export.");
                    }
                    if outcome.disk_reclaimed_bytes > 0 {
                        println!(
                            "[GC] Reclaimed {:.2} MiB of stale build artifacts (rolling keep={} gens)",
                            (outcome.disk_reclaimed_bytes as f64) / (1024.0 * 1024.0),
                            cfg.gc_keep_window
                        );
                    }
                    if outcome.token_usage.total_tokens() > 0 {
                        let total_calls: u64 = outcome
                            .token_usage
                            .per_language
                            .values()
                            .map(|s| u64::from(s.calls))
                            .sum();
                        println!(
                            "[TOKENS] total={} (prompt={}, completion={}, repair={}, calls={})",
                            outcome.token_usage.total_tokens(),
                            outcome.token_usage.prompt_tokens,
                            outcome.token_usage.completion_tokens,
                            outcome.token_usage.repair_tokens,
                            total_calls
                        );
                        for (lang_k, st) in &outcome.token_usage.per_language {
                            println!(
                                "  └─ {}: {} tok (in={}, out={}, repair={}, calls={})",
                                lang_k,
                                st.total_tokens(),
                                st.prompt_tokens,
                                st.completion_tokens,
                                st.repair_tokens,
                                st.calls
                            );
                        }
                    }
                    for discarded in &outcome.discarded_finalists {
                        println!("[DUEL] discarded {discarded}");
                    }
                    if let Some(duel) = &outcome.confirmation {
                        println!("[DUEL] champion against the original on fresh inputs: {duel}");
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
                        std::fs::write(&out_file, code).map_err(|e| {
                            format!("failed exporting champion {}: {e}", out_file.display())
                        })?;
                        println!("EXPORTED CHAMPION -> {}", out_file.display());
                    }
                    if let Some(path) = report_json {
                        save_outcome_json(&outcome, &path).map_err(|e| {
                            format!("failed writing report JSON {}: {e}", path.display())
                        })?;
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
            corpus_profile,
            corpus_dir,
        } => {
            let cand_lang = Language::from_path(&candidate);
            let backend = backend
                .as_deref()
                .map(|s| parse_backend(s, cand_lang))
                .transpose()?;
            warn_about_isolation();
            let corpus_cfg = CorpusConfig {
                custom_corpus_dir: corpus_dir,
                profile: corpus_profile,
                ..Default::default()
            };
            let corpus = Corpus::generate(&corpus_cfg).unwrap_or_else(|e| {
                eprintln!("corpus error: {e}");
                std::process::exit(1);
            });
            let tc = ToolchainStatus::detect();
            let base_lang = Language::from_path(&baseline);
            let base_backend = adapter_for(base_lang).default_backend(&tc);
            let cand_backend =
                backend.unwrap_or_else(|| adapter_for(cand_lang).default_backend(&tc));
            let allow_unsafe = security_profile.allow_unsafe_rust();

            let base_code = std::fs::read_to_string(&baseline).unwrap_or_else(|e| {
                eprintln!("failed reading baseline: {e}");
                std::process::exit(1);
            });
            let cand_code = std::fs::read_to_string(&candidate).unwrap_or_else(|e| {
                eprintln!("failed reading candidate: {e}");
                std::process::exit(1);
            });
            if let Err(reason) = validate_source(cand_lang, &cand_code, allow_unsafe) {
                eprintln!("candidate rejected before compiling: {reason}");
                std::process::exit(1);
            }

            let _lock = lock_workspace(&workdir)?;
            let base_art = compile_candidate_with_toolchain(
                &workdir.join("baseline"),
                "eval_baseline",
                base_lang,
                base_backend,
                &base_code,
                &tc,
                allow_unsafe,
            )
            .unwrap_or_else(|e| {
                eprintln!("baseline compile failed: {e}");
                std::process::exit(1);
            });

            let oracle = BaselineOracle::establish_with_scale(
                &base_art.binary_path,
                Some(&base_art.work_dir),
                base_lang,
                base_art.binary_bytes,
                &corpus,
                1,
                bench_runs,
                defaults::TIMEOUT_MS,
                bench_scale.max(1),
            )
            .unwrap_or_else(|e| {
                eprintln!("oracle setup failed: {e}");
                std::process::exit(1);
            });

            let cand_art = compile_candidate_with_toolchain(
                &workdir.join("candidate"),
                "eval_candidate",
                cand_lang,
                cand_backend,
                &cand_code,
                &tc,
                allow_unsafe,
            )
            .unwrap_or_else(|e| {
                eprintln!("candidate compile failed: {e}");
                std::process::exit(1);
            });

            let gate1 = oracle.verify_gate1_with_policy(
                cand_art.gate1_binary(),
                &corpus,
                cand_lang,
                !allow_unsafe,
            );
            let mut report = oracle.benchmark_gate2_with_quality(
                &cand_art.binary_path,
                Some(&cand_art.work_dir),
                cand_lang,
                cand_art.binary_bytes,
                &corpus,
                1,
                bench_runs,
                &ScoreWeights::default(),
                gate1,
                cand_art.budget_warnings.clone(),
                cand_art.warning_count,
            );
            // Only the duel uses new inputs and takes turns, so its score replaces the first one.
            let duel = if report.gate1.passed {
                DuelGround::prepare_scaled(
                    &base_art.binary_path,
                    base_lang,
                    &corpus_cfg,
                    bench_runs,
                    defaults::TIMEOUT_MS,
                    bench_scale,
                )?
                .settle_with_details(
                    &mut report,
                    cand_art.gate1_binary(),
                    &cand_art.binary_path,
                    cand_lang,
                    !allow_unsafe,
                    &oracle.baseline_telemetry,
                    &ScoreWeights::default(),
                )
            } else {
                None
            };
            let (duel, duel_details) = duel.unzip();
            let out = serde_json::json!({
                "duel": duel,
                "duel_details": duel_details,
                "baseline_source_sha256": sha256_hex(base_code.as_bytes()),
                "language": cand_lang.as_str(),
                "backend": cand_backend.as_str(),
                "compiler_used": cand_art.compiler_used,
                "safety_guarantee": cand_art.safety_guarantee,
                "compile_ms": cand_art.compile_ms,
                "baseline_sha256": oracle.expected_sha256,
                "custom_examples": corpus.custom_count,
                "report": report,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
            );
            if !report.gate1.passed {
                return Err(format!(
                    "candidate failed verification: {}",
                    report
                        .gate1
                        .failure_reason
                        .as_deref()
                        .unwrap_or("unknown failure")
                ));
            }
        }
        #[cfg(feature = "ai")]
        Commands::IngestReviews {
            file,
            repo,
            pr,
            target,
            db,
            no_anonymize,
        } => {
            let anonymize = !no_anonymize;
            let res = if let Some(path) = file {
                redforge_evolve::review_ingest::ingest_reviews_file(&path, &db, &target, anonymize)
            } else if let (Some(r), Some(num)) = (repo, pr) {
                redforge_evolve::review_ingest::ingest_github_pr_reviews(
                    &r, num, &db, &target, anonymize,
                )
            } else {
                Err(
                    "provide either `--file <reviews.json>` or `--repo <owner/repo> --pr <N>`"
                        .into(),
                )
            };
            match res {
                Ok(rep) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
                    );
                }
                Err(e) => {
                    eprintln!("INGEST REVIEWS ERROR: {e}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "ai")]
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
        Commands::Sweep {
            target,
            name,
            security_profile,
            corpus_profile,
            corpus_dir,
            bench_runs,
            bench_scale,
            timeout_ms,
            no_pgo,
            require_all,
            workdir,
            report_json,
            report_md,
        } => {
            warn_about_isolation();
            let cfg = redforge_core::gate25::Gate25Config {
                target_name: name,
                source_path: target,
                workspace_dir: workdir,
                security_profile,
                corpus: CorpusConfig {
                    custom_corpus_dir: corpus_dir,
                    profile: corpus_profile,
                    ..Default::default()
                },
                warmup_runs: 1,
                bench_runs: bench_runs.max(1),
                bench_scale: bench_scale.max(1),
                timeout_ms,
                weights: ScoreWeights::default(),
                enable_pgo: !no_pgo,
            };
            let _lock = lock_workspace(&cfg.workspace_dir)?;
            match redforge_core::gate25::run_gate25_sweep(&cfg) {
                Ok(report) => {
                    let md = report.to_markdown();
                    println!("{md}");
                    if let Some(p) = report_md {
                        std::fs::write(&p, &md).map_err(|e| {
                            format!("failed writing sweep Markdown {}: {e}", p.display())
                        })?;
                    }
                    if let Some(p) = report_json {
                        let js =
                            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                        std::fs::write(&p, js).map_err(|e| {
                            format!("failed writing sweep JSON {}: {e}", p.display())
                        })?;
                    }
                    if require_all {
                        exit_if_unverified("sweep", &report.failures());
                    }
                }
                Err(e) => {
                    eprintln!("REDFORGE SWEEP ERROR: {e}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "ai")]
        Commands::Mcp { db } => {
            if let Err(e) = run_mcp_stdio_server(db) {
                eprintln!("MCP server error: {e}");
                std::process::exit(1);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_preserves_drive_letters_with_and_without_prefixes() {
        for path in [r"C:\ruta\a.rs", "c:/ruta/a.rs", r"D:\ruta\a.rs"] {
            assert_eq!(
                parse_arena_entry(path).unwrap(),
                (Language::Rust, None, path.into())
            );
            assert_eq!(
                parse_arena_entry(&format!("rs:{path}")).unwrap(),
                (Language::Rust, None, path.into())
            );
            assert_eq!(
                parse_arena_entry(&format!("rs:cargo:{path}")).unwrap(),
                (Language::Rust, Some(Backend::Llvm), path.into())
            );
        }
        assert_eq!(
            parse_arena_entry("c:main.c").unwrap(),
            (Language::C, None, "main.c".into())
        );
    }

    #[test]
    fn aliases_still_work_and_bad_prefixes_fail() {
        assert_eq!(
            parse_lang_csv("rs,c++,cc,rt,golang").unwrap().0,
            [
                Language::Rust,
                Language::Cpp,
                Language::Rattle,
                Language::Go
            ]
        );
        assert_eq!(
            parse_security_profile("max-perf").unwrap(),
            SecurityProfile::Relaxed
        );
        assert_eq!(
            parse_corpus_profile("sec").unwrap(),
            CorpusProfile::Security
        );
        assert_eq!(parse_corpus_profile("dos").unwrap(), CorpusProfile::Stress);
        assert!(
            parse_arena_entry("rust:llmv:f.rs")
                .unwrap_err()
                .contains("llvm")
        );
        assert!(
            parse_arena_entry("rs:clang:f.rs")
                .unwrap_err()
                .contains("llvm")
        );
        assert!(parse_arena_entry("ruts:f.rs").unwrap_err().contains("rust"));
    }
}
