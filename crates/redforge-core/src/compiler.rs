#![forbid(unsafe_code)]

use crate::contract::{Backend, Language};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolchainStatus {
    pub blood_available: bool,
    pub blood_version: Option<String>,
    pub forge_available: bool,
    pub forge_version: Option<String>,
    pub cargo_available: bool,
    pub cargo_version: Option<String>,
    pub perf_available: bool,
    pub gnu_time_available: bool,
    pub windows_rss_fallback: bool,
}

impl ToolchainStatus {
    pub fn detect() -> Self {
        let blood_version = probe_version("blood", &["--version"]);
        let forge_version = probe_forge();
        let cargo_version = probe_version("cargo", &["--version"]);
        let perf_available = probe_version("perf", &["--version"]).is_some();
        let gnu_time_available = Path::new("/usr/bin/time").exists();

        Self {
            blood_available: blood_version.is_some(),
            blood_version,
            forge_available: forge_version.is_some(),
            forge_version,
            cargo_available: cargo_version.is_some(),
            cargo_version,
            perf_available,
            gnu_time_available,
            windows_rss_fallback: cfg!(windows),
        }
    }
}

/// Unified Forge compiler probe shared between `ToolchainStatus::detect()` and `compile_rust()`.
pub fn probe_forge() -> Option<String> {
    probe_version("forge", &["--forge-version"])
        .or_else(|| probe_version("forge", &["--version"]))
        .or_else(|| probe_version("rforge", &["--forge-version"]))
}

fn probe_version(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(s);
        }
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if !err.is_empty() {
            return Some(err);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileArtifact {
    pub work_dir: PathBuf,
    pub binary_path: PathBuf,
    pub compile_ms: f64,
    pub binary_bytes: u64,
    pub compiler_used: String,
    pub diagnostics: String,
    pub budget_warnings: Vec<String>,
}

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Compiler `{compiler}` failed:\n{stderr}")]
    BuildFailed { compiler: String, stderr: String },
    #[error("Expected binary not found at {0}")]
    MissingBinary(PathBuf),
}

pub fn compile_candidate(
    work_dir: &Path,
    crate_name: &str,
    language: Language,
    backend: Backend,
    source_code: &str,
    use_forge_if_available: bool,
) -> Result<CompileArtifact, CompileError> {
    compile_candidate_with_safety(
        work_dir,
        crate_name,
        language,
        backend,
        source_code,
        use_forge_if_available,
        false,
    )
}

/// Compiles a candidate with explicit control over whether `unsafe` Rust code is permitted.
pub fn compile_candidate_with_safety(
    work_dir: &Path,
    crate_name: &str,
    language: Language,
    backend: Backend,
    source_code: &str,
    use_forge_if_available: bool,
    allow_unsafe_rust: bool,
) -> Result<CompileArtifact, CompileError> {
    fs::create_dir_all(work_dir.join("src"))?;
    match language {
        Language::Rust => compile_rust(
            work_dir,
            crate_name,
            backend,
            source_code,
            use_forge_if_available,
            allow_unsafe_rust,
        ),
        Language::Blood => compile_blood(work_dir, crate_name, source_code),
    }
}

/// Removes directories of losing candidates after a generation completes, keeping only
/// directories referenced by the winning beam.
pub fn cleanup_losing_candidates(candidate_dirs: &[PathBuf], keep_dirs: &[PathBuf]) {
    for dir in candidate_dirs {
        let should_keep = keep_dirs.iter().any(|k| k == dir);
        if !should_keep && dir.exists() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn resolve_shared_target_dir(work_dir: &Path) -> Result<PathBuf, std::io::Error> {
    let parent = work_dir.parent().unwrap_or(work_dir);
    let target_dir = parent.join(".shared_target");
    fs::create_dir_all(&target_dir)?;
    Ok(fs::canonicalize(&target_dir).unwrap_or(target_dir))
}

fn compile_rust(
    work_dir: &Path,
    crate_name: &str,
    backend: Backend,
    source_code: &str,
    forge_available: bool,
    allow_unsafe_rust: bool,
) -> Result<CompileArtifact, CompileError> {
    // Empty `[workspace]` isolates the generated candidate from any parent Cargo workspace.
    let cargo_toml = format!(
        "[workspace]\n\n[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\nlto = \"thin\"\ncodegen-units = 1\nstrip = true\n"
    );
    fs::write(work_dir.join("Cargo.toml"), cargo_toml)?;
    fs::write(work_dir.join("src/main.rs"), source_code)?;

    let shared_target_dir = resolve_shared_target_dir(work_dir)?;

    let (bin, args, label) = match (backend, forge_available) {
        (Backend::Forge, true) => (
            "forge",
            vec!["build", "--release"],
            "forge-native".to_string(),
        ),
        (Backend::Llvm, true) => (
            "forge",
            vec!["build", "--release", "--llvm"],
            "forge-llvm".to_string(),
        ),
        _ => (
            "cargo",
            vec!["build", "--release"],
            "cargo-llvm".to_string(),
        ),
    };

    let t0 = Instant::now();
    let mut cmd = Command::new(bin);
    cmd.current_dir(work_dir)
        .args(&args)
        .env("CARGO_TARGET_DIR", &shared_target_dir)
        .env("FORGE_STORE_INCREMENTAL", "1");

    if !allow_unsafe_rust {
        let rustflags = match std::env::var("RUSTFLAGS") {
            Ok(existing) if !existing.trim().is_empty() => {
                format!("{existing} -F unsafe-code")
            }
            _ => "-F unsafe-code".to_string(),
        };
        cmd.env("RUSTFLAGS", rustflags);
    }

    let output = cmd.output()?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !output.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: label,
            stderr: truncate_stderr(&String::from_utf8_lossy(&output.stderr), 2500),
        });
    }

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let shared_bin = shared_target_dir
        .join("release")
        .join(format!("{crate_name}{exe_suffix}"));
    let local_bin = work_dir
        .join("target")
        .join("release")
        .join(format!("{crate_name}{exe_suffix}"));

    let binary_path = if shared_bin.exists() {
        shared_bin
    } else if local_bin.exists() {
        local_bin
    } else {
        return Err(CompileError::MissingBinary(shared_bin));
    };
    let binary_bytes = fs::metadata(&binary_path)?.len();

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        compile_ms,
        binary_bytes,
        compiler_used: label,
        diagnostics: truncate_stderr(&String::from_utf8_lossy(&output.stderr), 800),
        budget_warnings: Vec::new(),
    })
}

fn detect_blood_namespace(source_code: &str) -> Option<String> {
    for line in source_code.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("namespace ") {
            let ns = rest.trim().trim_end_matches(';').trim();
            if !ns.is_empty() {
                return Some(ns.to_string());
            }
        }
    }
    None
}

fn compile_blood(
    work_dir: &Path,
    pkg_name: &str,
    source_code: &str,
) -> Result<CompileArtifact, CompileError> {
    let safe_pkg = pkg_name.replace('-', "_");
    let (namespace, final_source) = match detect_blood_namespace(source_code) {
        Some(ns) => (ns, source_code.to_string()),
        None => (
            safe_pkg.clone(),
            format!("namespace {safe_pkg}\n\n{source_code}"),
        ),
    };

    let package_blood = format!(
        "Package {{\n    name: \"{safe_pkg}\"\n    version: \"0.1.0\"\n    src: \"src\"\n    entry: \"{namespace}.main\"\n}}\n"
    );
    fs::write(work_dir.join("package.blood"), package_blood)?;
    fs::write(work_dir.join("src/main.blood"), final_source)?;

    let t0 = Instant::now();

    // Gate 0: Sub-second incremental type, ownership, effect, and @budget check
    let check_out = Command::new("blood")
        .current_dir(work_dir)
        .args(["check"])
        .output()?;

    let check_diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&check_out.stdout),
        String::from_utf8_lossy(&check_out.stderr)
    );

    if !check_out.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: "blood-check".into(),
            stderr: truncate_stderr(&check_diag, 2500),
        });
    }

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let out_name = format!("{safe_pkg}{exe_suffix}");

    // Native release build with thin LTO
    let build_out = Command::new("blood")
        .current_dir(work_dir)
        .args(["build", "--release", "--lto=thin", "-o", &out_name])
        .output()?;

    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let build_diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );

    if !build_out.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: "blood-release".into(),
            stderr: truncate_stderr(&build_diag, 2500),
        });
    }

    let candidates = [
        work_dir.join(&out_name),
        work_dir.join("build").join("release").join(&out_name),
        work_dir.join("target").join("release").join(&out_name),
        work_dir.join(format!("{pkg_name}{exe_suffix}")),
    ];
    let binary_path = candidates
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| CompileError::MissingBinary(work_dir.join(&out_name)))?;

    let binary_bytes = fs::metadata(&binary_path)?.len();
    let combined_diag = format!("{check_diag}\n{build_diag}");
    let budget_warnings = extract_blood_budget_warnings(&combined_diag);

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        compile_ms,
        binary_bytes,
        compiler_used: "blood-0.0.22".into(),
        diagnostics: truncate_stderr(&combined_diag, 800),
        budget_warnings,
    })
}

pub fn extract_blood_budget_warnings(diagnostics: &str) -> Vec<String> {
    diagnostics
        .lines()
        .map(str::trim)
        .filter(|line| {
            let low = line.to_lowercase();
            low.contains("@budget") || low.contains("budget") || low.contains("alloc")
        })
        .take(6)
        .map(|s| s.to_string())
        .collect()
}

fn truncate_stderr(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("\n...[truncated]");
        out
    }
}
