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
    #[serde(default)]
    pub warning_count: u32,
}

/// Summary of reclaimed build directories and stale `.shared_target` artifacts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CleanReport {
    pub removed_dirs: usize,
    pub removed_files: usize,
    pub reclaimed_bytes: u64,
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

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

fn parse_gen_prefix(name: &str, prefix: &str) -> Option<u32> {
    let rest = name.strip_prefix(prefix)?;
    let end = rest.find('_')?;
    rest[..end].parse::<u32>().ok()
}

fn crate_prefix_from_dir(dir: &Path) -> Option<String> {
    let name = dir.file_name()?.to_str()?;
    // gen_<G>_<ID>_r<A> -> rf_g<G>_<id_lower>
    let rest = name.strip_prefix("gen_")?;
    let mut parts = rest.split('_');
    let gen_num = parts.next()?;
    let id = parts.next()?;
    Some(format!("rf_g{gen_num}_{}", id.to_ascii_lowercase()))
}

/// Sliding-window rolling garbage collector for multi-generation (`--persistent`) workspaces.
/// Keeps:
/// 1. Original user source files (never touched) and `baseline/`.
/// 2. Any directory listed in `keep_dirs` (active beam + `best_for_output_lang`).
/// 3. Recent generations within `[current_gen - keep_window ..= current_gen]` (default `keep_window = 2`).
///
/// Also sweeps stale candidate binaries & dep files (`rf_g<G>_*`) inside `.shared_target/release{,/deps}`
/// while keeping compiled std/dependency caches warm so disk usage stays bounded.
pub fn gc_stale_workspace_artifacts(
    workspace_dir: &Path,
    current_gen: u32,
    keep_window: u32,
    keep_dirs: &[PathBuf],
) -> CleanReport {
    let mut report = CleanReport::default();
    if !workspace_dir.exists() {
        return report;
    }

    let keep_crates: Vec<String> = keep_dirs
        .iter()
        .filter_map(|p| crate_prefix_from_dir(p))
        .collect();

    // 1. Reclaim stale `gen_<G>_*` candidate directories older than `keep_window`
    if let Ok(entries) = fs::read_dir(workspace_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(g) = parse_gen_prefix(name, "gen_")
                && g.saturating_add(keep_window) < current_gen
                && !keep_dirs.iter().any(|k| k == &path)
            {
                let sz = dir_size_bytes(&path);
                if fs::remove_dir_all(&path).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    // 2. Sweep stale candidate artifacts (`rf_g<G>_*`) inside `.shared_target/release` & `deps`
    let shared_release = workspace_dir.join(".shared_target").join("release");
    for scan_dir in [shared_release.clone(), shared_release.join("deps")] {
        let Ok(entries) = fs::read_dir(&scan_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(g) = parse_gen_prefix(name, "rf_g")
                && g.saturating_add(keep_window) < current_gen
                && !keep_crates.iter().any(|kp| name.starts_with(kp))
            {
                let sz = dir_size_bytes(&path);
                let ok = if path.is_dir() {
                    fs::remove_dir_all(&path).is_ok()
                } else {
                    fs::remove_file(&path).is_ok()
                };
                if ok {
                    report.removed_files += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    report
}

/// Safe standalone cleaner for `redforge clean`: removes temporary build/candidate directories
/// inside `workspace_dir` without ever touching original user source files or SQLite `.db` files.
pub fn clean_workspace(workspace_dir: &Path, keep_shared_cache: bool) -> CleanReport {
    let mut report = CleanReport::default();
    if !workspace_dir.exists() {
        return report;
    }

    if let Ok(entries) = fs::read_dir(workspace_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name == ".shared_target" {
                if !keep_shared_cache {
                    let sz = dir_size_bytes(&path);
                    if fs::remove_dir_all(&path).is_ok() {
                        report.removed_dirs += 1;
                        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                    }
                } else {
                    // Only remove ephemeral candidate binaries/deps while preserving shared dependency cache
                    let rel = path.join("release");
                    for sub in [rel.clone(), rel.join("deps")] {
                        if let Ok(sub_entries) = fs::read_dir(&sub) {
                            for se in sub_entries.flatten() {
                                let sp = se.path();
                                let Some(sn) = sp.file_name().and_then(|n| n.to_str()) else {
                                    continue;
                                };
                                if sn.starts_with("rf_g")
                                    || sn.starts_with("mcp_cand_")
                                    || sn.starts_with("eval_")
                                {
                                    let sz = dir_size_bytes(&sp);
                                    if fs::remove_file(&sp).is_ok() {
                                        report.removed_files += 1;
                                        report.reclaimed_bytes =
                                            report.reclaimed_bytes.saturating_add(sz);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if path.is_dir()
                && (name.starts_with("gen_")
                    || name == "baseline"
                    || name.starts_with("baseline_")
                    || name.starts_with("cand_")
                    || name.starts_with("evolve_")
                    || name == "candidate")
            {
                let sz = dir_size_bytes(&path);
                if fs::remove_dir_all(&path).is_ok() {
                    report.removed_dirs += 1;
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(sz);
                }
            }
        }
    }

    report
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

    let stderr_text = String::from_utf8_lossy(&output.stderr);
    let warning_count = count_compiler_warnings(&stderr_text);

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        compile_ms,
        binary_bytes,
        compiler_used: label,
        diagnostics: truncate_stderr(&stderr_text, 800),
        budget_warnings: Vec::new(),
        warning_count,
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
    let warning_count = count_compiler_warnings(&combined_diag);

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path,
        compile_ms,
        binary_bytes,
        compiler_used: "blood-0.0.22".into(),
        diagnostics: truncate_stderr(&combined_diag, 800),
        budget_warnings,
        warning_count,
    })
}

/// Counts actionable compiler warning lines (ignoring Cargo's trailing summary line `generated N warning(s)`).
pub fn count_compiler_warnings(diagnostics: &str) -> u32 {
    diagnostics
        .lines()
        .map(str::trim_start)
        .filter(|line| {
            let is_warn = line.starts_with("warning:") || line.starts_with("warning[");
            let is_summary = line.contains("generated ") && line.contains(" warning");
            is_warn && !is_summary
        })
        .count() as u32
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_actionable_warnings_excluding_summary_line() {
        let diag = "warning: unused variable: `x`\n  --> src/main.rs:2:9\nwarning[unused_mut]: variable does not need to be mutable\nwarning: `rf_g1_p1` (bin \"rf_g1_p1\") generated 2 warnings\n";
        assert_eq!(count_compiler_warnings(diag), 2);
    }

    #[test]
    fn rolling_gc_and_clean_preserve_baseline_window_and_user_files() {
        let tmp = std::env::temp_dir().join(format!("redforge_gc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let rel = tmp.join(".shared_target/release");
        let deps = rel.join("deps");
        fs::create_dir_all(&deps).expect("mkdir deps");
        fs::create_dir_all(tmp.join("baseline")).expect("mkdir base");
        fs::write(tmp.join("baseline/src.rs"), "fn main() {}").expect("write base");
        fs::write(tmp.join("redforge_memory.db"), b"sqlite-keep").expect("write db");

        let g1_keep = tmp.join("gen_1_P1_r0");
        let g1_stale = tmp.join("gen_1_P2_r0");
        let g2_win = tmp.join("gen_2_P1_r0");
        let g4_cur = tmp.join("gen_4_P1_r0");
        for d in [&g1_keep, &g1_stale, &g2_win, &g4_cur] {
            fs::create_dir_all(d).expect("mkdir gen");
            fs::write(d.join("payload.bin"), vec![1u8; 4096]).expect("write");
        }
        fs::write(rel.join("rf_g1_p1"), vec![2u8; 2048]).expect("write");
        fs::write(rel.join("rf_g1_p2"), vec![3u8; 2048]).expect("write");
        fs::write(rel.join("rf_g2_p1"), vec![4u8; 2048]).expect("write");
        fs::write(rel.join("redforge_baseline"), vec![5u8; 2048]).expect("write");
        fs::write(deps.join("libshared_dep.rlib"), vec![6u8; 2048]).expect("write");

        // On Gen 4 with keep_window=2: Gen 1 stale dir & binary are reclaimed, while Gen 1 protected beam,
        // Gen 2..4 window, baseline, and shared dep cache stay intact.
        let gc = gc_stale_workspace_artifacts(&tmp, 4, 2, std::slice::from_ref(&g1_keep));
        assert_eq!(gc.removed_dirs, 1);
        assert_eq!(gc.removed_files, 1);
        assert!(gc.reclaimed_bytes >= 6144);
        assert!(g1_keep.exists(), "protected beam dir must survive");
        assert!(!g1_stale.exists(), "stale gen_1 dir must be pruned");
        assert!(g2_win.exists(), "gen_2 within keep_window=2 must survive");
        assert!(g4_cur.exists(), "current gen must survive");
        assert!(
            rel.join("rf_g1_p1").exists(),
            "protected beam binary must survive"
        );
        assert!(
            !rel.join("rf_g1_p2").exists(),
            "stale gen_1 binary must be pruned"
        );
        assert!(
            rel.join("redforge_baseline").exists(),
            "baseline binary must survive"
        );
        assert!(
            deps.join("libshared_dep.rlib").exists(),
            "shared dep cache must survive"
        );

        // Standalone clean with keep_shared_cache=true removes temp dirs & rf_g* binaries,
        // keeps shared deps AND never touches SQLite .db!
        let cl = clean_workspace(&tmp, true);
        assert!(cl.removed_dirs >= 4);
        assert!(deps.join("libshared_dep.rlib").exists());
        assert!(tmp.join("redforge_memory.db").exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
