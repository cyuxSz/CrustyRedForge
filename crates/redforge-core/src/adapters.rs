#![forbid(unsafe_code)]

//! Pluggable `LanguageAdapter` architecture decoupling `redforge-core` from individual compilers.
//!
//! Tier 1 (Core Systems Pack):
//! - `RustAdapter`  (Forge native + LLVM, `#![forbid(unsafe_code)]` / `-F unsafe-code`)
//! - `BloodAdapter` (Blood dynamic version, `blood check` + `blood build --release --lto=thin` + `@budget`)
//! - `ZigAdapter`   (Zig: 2-stage `ReleaseSafe` Gate 1 -> `ReleaseFast` Gate 2 in strict mode)
//! - `CAdapter`     (C17/C23: 2-stage Clang/GCC `ASan+UBSan` Gate 1 -> `-O3` Gate 2 in strict mode)
//! - `CppAdapter`   (C++20/23: 2-stage Clang++/G++ `ASan+UBSan` Gate 1 -> `-O3` Gate 2 in strict mode)
//!
//! Tier 2 (Formal Verification Pack — optional, Linux x86_64):
//! - `RattleAdapter` (Anthropic Rattle + AnTT proofs: `rattle-proved` vs `rattle-unproved`)

use crate::compiler::{
    CompileArtifact, CompileError, ToolchainStatus, compile_blood_internal, compile_rust_internal,
    count_compiler_warnings, truncate_stderr,
};
use crate::compiler::{compiler_command, run_compiler};
use crate::contract::{Backend, Language};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Per-language compilation, safety, and prompt-guidance adapter.
pub trait LanguageAdapter: Send + Sync {
    fn language(&self) -> Language;
    fn default_backend(&self, tc: &ToolchainStatus) -> Backend;
    fn allowed_backends(&self) -> &'static [Backend];
    fn is_available(&self, tc: &ToolchainStatus) -> bool;

    /// True when Gate 1 / runtime execution needs `RLIMIT_AS` disabled (e.g. ASan shadow maps,
    /// Zig/Rattle large virtual arenas). Peak RSS anti-DoS & CPU time limits remain enforced.
    fn needs_relaxed_as_limit(&self, strict: bool) -> bool;

    /// Human-readable safety guarantee printed in CLI/Arena/MCP tables.
    fn safety_label(&self, backend: Backend, strict: bool) -> &'static str;

    /// Concise per-language rules injected into LLM prompts only when this language is active.
    fn prompt_rules(&self) -> &'static str;

    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError>;
}

static RUST_ADAPTER: RustAdapter = RustAdapter;
static BLOOD_ADAPTER: BloodAdapter = BloodAdapter;
static ZIG_ADAPTER: ZigAdapter = ZigAdapter;
static C_ADAPTER: CAdapter = CAdapter;
static CPP_ADAPTER: CppAdapter = CppAdapter;
static RATTLE_ADAPTER: RattleAdapter = RattleAdapter;

pub fn adapter_for(lang: Language) -> &'static dyn LanguageAdapter {
    match lang {
        Language::Rust => &RUST_ADAPTER,
        Language::Blood => &BLOOD_ADAPTER,
        Language::Zig => &ZIG_ADAPTER,
        Language::C => &C_ADAPTER,
        Language::Cpp => &CPP_ADAPTER,
        Language::Rattle => &RATTLE_ADAPTER,
        Language::Go => &crate::go::GoAdapter,
    }
}

/// Returns all languages whose compiler toolchain is installed on the host.
pub fn available_languages(tc: &ToolchainStatus) -> Vec<Language> {
    Language::all()
        .iter()
        .copied()
        .filter(|&lang| adapter_for(lang).is_available(tc))
        .collect()
}

/// Resolves the Rattle binary path from `RATTLE_HOME/bin/rattle` or `PATH`.
pub fn resolve_rattle_bin() -> PathBuf {
    if let Ok(home) = std::env::var("RATTLE_HOME") {
        let candidate = PathBuf::from(home).join("bin").join("rattle");
        if candidate.exists() {
            return candidate;
        }
    }
    PathBuf::from("rattle")
}

// ============================================================================
// 1. RustAdapter
// ============================================================================
pub struct RustAdapter;

impl LanguageAdapter for RustAdapter {
    fn language(&self) -> Language {
        Language::Rust
    }

    fn default_backend(&self, tc: &ToolchainStatus) -> Backend {
        if tc.forge_available {
            Backend::Forge
        } else {
            Backend::Llvm
        }
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::Forge, Backend::Llvm]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.cargo_available || tc.forge_available
    }

    fn needs_relaxed_as_limit(&self, _strict: bool) -> bool {
        false
    }

    fn safety_label(&self, _backend: Backend, strict: bool) -> &'static str {
        if strict {
            "forbid(unsafe)"
        } else {
            "relaxed(unsafe/SIMD)"
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "Rust (edition 2024): stdlib only, 64KB BufReader/BufWriter over stdin/stdout, reusable scratch buffers, zero heap allocs per frame, no `.clone()` or `Arc<Mutex<_>>` to quiet the borrow checker; use `wrapping_*`/`checked_*` math and `.get()`. No `std::fs`/`net`/`process`/`env`/`os`/`time`/`thread`, no `include*!`/`env!`/`asm!`, no `#[path]`/`#[link]`, and no macro that builds a path, an import or an attribute. Strict mode enforces #![forbid(unsafe_code)]."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        let mut art = compile_rust_internal(
            work_dir,
            crate_name,
            backend,
            source_code,
            tc.forge_available,
            allow_unsafe,
        )?;
        art.safety_guarantee = self.safety_label(backend, !allow_unsafe).into();
        Ok(art)
    }
}

// ============================================================================
// 2. BloodAdapter
// ============================================================================
pub struct BloodAdapter;

impl LanguageAdapter for BloodAdapter {
    fn language(&self) -> Language {
        Language::Blood
    }

    fn default_backend(&self, _tc: &ToolchainStatus) -> Backend {
        Backend::Blood
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::Blood]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.blood_available
    }

    fn needs_relaxed_as_limit(&self, _strict: bool) -> bool {
        false
    }

    fn safety_label(&self, _backend: Backend, _strict: bool) -> &'static str {
        "blood-caps[.Stdio]+check"
    }

    fn prompt_rules(&self) -> &'static str {
        "Blood (v0.0.24): package.blood has `entry: \"<ns>.main\"` and locks `caps: [.Stdio]` + `test_caps: []`; write `namespace <ns>` with no `import` (use full `std.*` paths), `pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError }`, `Vec` is in prelude (NO `std.collections`), indices are `u64` (NO `.to_usize()` / NO `as` casts — use `.to_u8()`/`.to_u32()`/`.to_u64()`), `@overflow(wrap)`, `[u8]` views (`v.view_of()`, `v.get_view(i)`), raw I/O with `std.sys.Stdio.read_all_bytes`/`std.bytes.Reader`/`std.bytes.Bytes`, `///` comments attached with no blank line, no `@budget` on hot leaf functions, `std.SecureMap` for untrusted keys, NO `std.perf`, `std.time`, `std.rand`, `std.fs_ops`, `dbg(...)`, `std.os`, `std.ffi`, or `extern`."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        let mut art = compile_blood_internal(
            work_dir,
            crate_name,
            source_code,
            tc.blood_version.as_deref(),
        )?;
        art.safety_guarantee = self.safety_label(backend, !allow_unsafe).into();
        Ok(art)
    }
}

// ============================================================================
// 3. ZigAdapter (2-stage: ReleaseSafe Gate 1 -> ReleaseFast Gate 2 in strict)
// ============================================================================
pub struct ZigAdapter;

impl LanguageAdapter for ZigAdapter {
    fn language(&self) -> Language {
        Language::Zig
    }

    fn default_backend(&self, _tc: &ToolchainStatus) -> Backend {
        Backend::ZigFast
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::ZigSafe, Backend::ZigFast]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.zig_available
    }

    fn needs_relaxed_as_limit(&self, _strict: bool) -> bool {
        true
    }

    fn safety_label(&self, backend: Backend, strict: bool) -> &'static str {
        match (backend, strict) {
            (Backend::ZigSafe, _) => "zig-ReleaseSafe",
            (Backend::ZigFast, true) => "zig-ReleaseSafe->Fast",
            (Backend::ZigFast, false) => "zig-ReleaseFast(relaxed)",
            _ => "zig",
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "Zig (0.14): single-file `src/main.zig` with `pub fn main() !void`, `std.io.bufferedReaderSize(65536, std.io.getStdIn().reader())` and `std.io.BufferedWriter(65536, @TypeOf(out)){ .unbuffered_writer = out }` (there is no `bufferedWriterSize`), `+%`/`*%` where wrapping is intended so ReleaseSafe does not trap, stack/comptime LUTs and `@Vector` SIMD; strict compiles Gate 1 with `-OReleaseSafe` (overflow/bounds checks) and Gate 2 with `-OReleaseFast`; use std.io for streams, bind `const std = @import(\"std\");` once and never rename it, no @field/std.Thread/std.posix/std.os/std.fs/std.net/std.process/std.c/std.DynLib/@embedFile/@cImport."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        fs::create_dir_all(work_dir.join("src"))?;
        let src_path = work_dir.join("src/main.zig");
        fs::write(&src_path, source_code)?;

        let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
        let t0 = Instant::now();
        let mut combined_diag = String::new();
        let zig_ver = tc
            .zig_version
            .as_deref()
            .and_then(|v| v.split_whitespace().next())
            .unwrap_or("0.14");

        let safe_bin = work_dir.join(format!("{crate_name}_safe{exe_suffix}"));
        let fast_bin = work_dir.join(format!("{crate_name}_fast{exe_suffix}"));

        let build_zig_mode =
            |mode: &str, out_bin: &Path, strip: bool| -> Result<String, CompileError> {
                let mut cmd = compiler_command("zig");
                cmd.current_dir(work_dir)
                    .args(["build-exe", "src/main.zig", mode])
                    .arg(format!("-femit-bin={}", out_bin.display()));
                if strip {
                    cmd.arg("-fstrip");
                }
                let out = run_compiler(cmd)?;
                let diag = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), out.stderr);
                if !out.status.success() {
                    return Err(CompileError::BuildFailed {
                        compiler: format!("zig-{zig_ver}({mode})"),
                        stderr: truncate_stderr(&diag, 2500),
                    });
                }
                Ok(diag)
            };

        let (binary_path, gate1_binary_path, label) = if backend == Backend::ZigSafe {
            combined_diag.push_str(&build_zig_mode("-OReleaseSafe", &safe_bin, true)?);
            (safe_bin, None, format!("zig-{zig_ver}-safe"))
        } else if !allow_unsafe {
            // Strict 2-stage: Gate 1 executes under ReleaseSafe; Gate 2 benchmarks ReleaseFast.
            let (safe, fast) = both(
                || build_zig_mode("-OReleaseSafe", &safe_bin, false),
                || build_zig_mode("-OReleaseFast", &fast_bin, true),
            );
            combined_diag.push_str(&safe?);
            combined_diag.push_str(&fast?);
            (
                fast_bin,
                Some(safe_bin),
                format!("zig-{zig_ver}-safe->fast"),
            )
        } else {
            combined_diag.push_str(&build_zig_mode("-OReleaseFast", &fast_bin, true)?);
            (fast_bin, None, format!("zig-{zig_ver}-fast"))
        };

        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !binary_path.exists() {
            return Err(CompileError::MissingBinary(binary_path));
        }
        let binary_bytes = fs::metadata(&binary_path)?.len();
        let warning_count = count_compiler_warnings(&combined_diag);

        Ok(CompileArtifact {
            work_dir: work_dir.to_path_buf(),
            binary_path,
            gate1_binary_path,
            compile_ms,
            binary_bytes,
            compiler_used: label,
            diagnostics: truncate_stderr(&combined_diag, 800),
            budget_warnings: Vec::new(),
            warning_count,
            safety_guarantee: self.safety_label(backend, !allow_unsafe).into(),
        })
    }
}

// ============================================================================
// 4. CAdapter & 5. CppAdapter (2-stage: ASan+UBSan Gate 1 -> -O3 Gate 2 in strict)
// ============================================================================
pub struct CAdapter;
pub struct CppAdapter;

/// Runs both builds of a candidate at once.
fn both<A: Send, B>(first: impl FnOnce() -> A + Send, second: impl FnOnce() -> B) -> (A, B) {
    std::thread::scope(|s| {
        let first = s.spawn(first);
        let second = second();
        match first.join() {
            Ok(first) => (first, second),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_c_family(
    work_dir: &Path,
    crate_name: &str,
    is_cpp: bool,
    backend: Backend,
    source_code: &str,
    tc: &ToolchainStatus,
    allow_unsafe: bool,
) -> Result<CompileArtifact, CompileError> {
    fs::create_dir_all(work_dir.join("src"))?;
    let src_name = if is_cpp { "src/main.cpp" } else { "src/main.c" };
    fs::write(work_dir.join(src_name), source_code)?;

    let (cc, std_flag, cc_label) = match (is_cpp, backend) {
        (false, Backend::Clang) if tc.clang_available => ("clang", "-std=c17", "clang-c17"),
        (false, Backend::Gcc) if tc.gcc_available => ("gcc", "-std=c17", "gcc-c17"),
        (false, _) if tc.clang_available => ("clang", "-std=c17", "clang-c17"),
        (false, _) => ("gcc", "-std=c17", "gcc-c17"),
        (true, Backend::Clang) if tc.clang_available => ("clang++", "-std=c++20", "clang++-c++20"),
        (true, Backend::Gcc) if tc.gcc_available => ("g++", "-std=c++20", "g++-c++20"),
        (true, _) if tc.clang_available => ("clang++", "-std=c++20", "clang++-c++20"),
        (true, _) => ("g++", "-std=c++20", "g++-c++20"),
    };

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let asan_bin = work_dir.join(format!("{crate_name}_asan{exe_suffix}"));
    let opt_bin = work_dir.join(format!("{crate_name}_opt{exe_suffix}"));
    let t0 = Instant::now();

    let checked_build = || -> Result<String, CompileError> {
        // Gate 1 mandatory sanitizer build (catches OOB, UAF, signed overflow, misaligned loads).
        // If `clang`/`clang++` is missing `libclang_rt.asan` on the host, transparently fall back to `gcc`/`g++`.
        let run_asan = |compiler_bin: &str| -> Result<(bool, String), CompileError> {
            let mut asan_cmd = compiler_command(compiler_bin);
            asan_cmd
                .current_dir(work_dir)
                .args([
                    std_flag,
                    "-O1",
                    "-g",
                    "-Wall",
                    "-Wextra",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    src_name,
                    "-o",
                ])
                .arg(&asan_bin);
            let asan_out = run_compiler(asan_cmd)?;
            let diag = format!(
                "{}\n{}",
                String::from_utf8_lossy(&asan_out.stdout),
                asan_out.stderr
            );
            Ok((asan_out.status.success(), diag))
        };

        let (mut ok, mut diag) = run_asan(cc)?;
        if !ok
            && cc.starts_with("clang")
            && tc.gcc_available
            && (diag.contains("libclang_rt.asan") || diag.contains("libasan"))
        {
            let fallback_cc = if is_cpp { "g++" } else { "gcc" };
            let (fb_ok, fb_diag) = run_asan(fallback_cc)?;
            ok = fb_ok;
            diag = fb_diag;
        }
        if !ok {
            return Err(CompileError::BuildFailed {
                compiler: format!("{cc_label}-asan"),
                stderr: truncate_stderr(&diag, 2500),
            });
        }
        Ok(diag)
    };

    // Gate 2 optimized release build
    let mut opt_cmd = compiler_command(cc);
    opt_cmd
        .current_dir(work_dir)
        .args([
            std_flag, "-O3", "-DNDEBUG", "-Wall", "-Wextra", src_name, "-o",
        ])
        .arg(&opt_bin);
    if !cfg!(windows) {
        opt_cmd.arg("-s");
    }
    let (opt_out, combined_diag, gate1_binary_path) = if allow_unsafe {
        (run_compiler(opt_cmd)?, None, None)
    } else {
        let (checked, opt) = both(checked_build, || run_compiler(opt_cmd));
        let checked = checked?;
        (opt?, Some(checked), Some(asan_bin.clone()))
    };
    let opt_diag = format!(
        "{}\n{}",
        String::from_utf8_lossy(&opt_out.stdout),
        opt_out.stderr
    );
    if !opt_out.status.success() {
        return Err(CompileError::BuildFailed {
            compiler: format!("{cc_label}-O3"),
            stderr: truncate_stderr(&opt_diag, 2500),
        });
    }

    // The checked build already reports the same warnings.
    let combined_diag = combined_diag.unwrap_or(opt_diag);
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !opt_bin.exists() {
        return Err(CompileError::MissingBinary(opt_bin));
    }
    let binary_bytes = fs::metadata(&opt_bin)?.len();
    let warning_count = count_compiler_warnings(&combined_diag);
    let label = if allow_unsafe {
        format!("{cc_label}-O3")
    } else {
        format!("{cc_label}-asan->O3")
    };

    Ok(CompileArtifact {
        work_dir: work_dir.to_path_buf(),
        binary_path: opt_bin,
        gate1_binary_path,
        compile_ms,
        binary_bytes,
        compiler_used: label,
        diagnostics: truncate_stderr(&combined_diag, 800),
        budget_warnings: Vec::new(),
        warning_count,
        safety_guarantee: if allow_unsafe {
            "c/c++-O3(relaxed)".into()
        } else {
            "ASan+UBSan->O3".into()
        },
    })
}

impl LanguageAdapter for CAdapter {
    fn language(&self) -> Language {
        Language::C
    }

    fn default_backend(&self, tc: &ToolchainStatus) -> Backend {
        if tc.clang_available {
            Backend::Clang
        } else {
            Backend::Gcc
        }
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::Clang, Backend::Gcc]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.clang_available || tc.gcc_available
    }

    fn needs_relaxed_as_limit(&self, strict: bool) -> bool {
        // ASan maps multi-TB shadow virtual memory in strict Gate 1.
        strict
    }

    fn safety_label(&self, _backend: Backend, strict: bool) -> &'static str {
        if strict {
            "C-ASan+UBSan->O3"
        } else {
            "C-O3(relaxed)"
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "C17: single-file `src/main.c` using `<stdio.h>`/`<stdint.h>`/`<stdlib.h>`/`<string.h>`, 64KB `setvbuf` on stdin/stdout, reusable heap/stack buffers (never `malloc(0)` or a NULL `fread`), unsigned wrapping math, checked decimal overflow (`acc > (UINT64_MAX - d) / 10`), only standard angle-bracket headers, zero UB (strict runs Gate 1 under `-fsanitize=address,undefined`), no threads and no system/popen/fopen/socket/getenv."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        let mut art = compile_c_family(
            work_dir,
            crate_name,
            false,
            backend,
            source_code,
            tc,
            allow_unsafe,
        )?;
        art.safety_guarantee = self.safety_label(backend, !allow_unsafe).into();
        Ok(art)
    }
}

impl LanguageAdapter for CppAdapter {
    fn language(&self) -> Language {
        Language::Cpp
    }

    fn default_backend(&self, tc: &ToolchainStatus) -> Backend {
        if tc.clang_available {
            Backend::Clang
        } else {
            Backend::Gcc
        }
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::Clang, Backend::Gcc]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.clang_available || tc.gcc_available
    }

    fn needs_relaxed_as_limit(&self, strict: bool) -> bool {
        strict
    }

    fn safety_label(&self, _backend: Backend, strict: bool) -> &'static str {
        if strict {
            "C++-ASan+UBSan->O3"
        } else {
            "C++-O3(relaxed)"
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "C++20: single-file `src/main.cpp` using `<cstdio>`/`<cstdint>`/`<vector>`/`<string_view>`, buffered `fread`/`fwrite`, unsigned wrapping math, only standard angle-bracket headers, zero UB (strict runs Gate 1 under `-fsanitize=address,undefined`), no system/popen/std::filesystem/std::ifstream."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        let mut art = compile_c_family(
            work_dir,
            crate_name,
            true,
            backend,
            source_code,
            tc,
            allow_unsafe,
        )?;
        art.safety_guarantee = self.safety_label(backend, !allow_unsafe).into();
        Ok(art)
    }
}

// ============================================================================
// 6. RattleAdapter (Tier 2 optional — Anthropic Rattle + AnTT proofs, Linux x86_64)
// ============================================================================
pub struct RattleAdapter;

impl LanguageAdapter for RattleAdapter {
    fn language(&self) -> Language {
        Language::Rattle
    }

    fn default_backend(&self, _tc: &ToolchainStatus) -> Backend {
        Backend::RattleProved
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::RattleProved, Backend::RattleUnproved]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.rattle_available
    }

    fn needs_relaxed_as_limit(&self, _strict: bool) -> bool {
        true
    }

    fn safety_label(&self, backend: Backend, _strict: bool) -> &'static str {
        match backend {
            Backend::RattleProved => "rattle-PROVED(AnTT)",
            _ => "rattle-UNPROVED(relaxed)",
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "Rattle (Linux x86-64 research preview): Rust-like syntax with AnTT `requires`/`ensures` contracts proved down to x86-64 machine code (`rattle-proved`); `rattle-unproved` skips all memory proofs and is only permitted in `--security-profile relaxed`."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        if backend == Backend::RattleUnproved && !allow_unsafe {
            return Err(CompileError::BuildFailed {
                compiler: "rattle-policy".into(),
                stderr: "rattle-unproved is forbidden in strict mode (use rattle-proved or --security-profile relaxed)".into(),
            });
        }
        fs::create_dir_all(work_dir.join("src"))?;
        let src_path = work_dir.join("src/main.rt");
        fs::write(&src_path, source_code)?;

        let out_bin = work_dir.join(crate_name);
        let rattle_bin = resolve_rattle_bin();
        let t0 = Instant::now();
        let mut cmd = compiler_command(&rattle_bin);
        cmd.current_dir(work_dir).arg("build");
        if backend == Backend::RattleUnproved {
            cmd.arg("--unproved");
        }
        cmd.arg("src/main.rt").arg("-o").arg(&out_bin);

        let out = run_compiler(cmd)?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let diag = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), out.stderr);
        let ver = tc
            .rattle_version
            .as_deref()
            .and_then(|s| s.split_whitespace().last())
            .unwrap_or("preview");
        let label = match backend {
            Backend::RattleProved => format!("rattle-{ver}-proved"),
            _ => format!("rattle-{ver}-unproved"),
        };

        if !out.status.success() {
            return Err(CompileError::BuildFailed {
                compiler: label,
                stderr: truncate_stderr(&diag, 2500),
            });
        }
        if !out_bin.exists() {
            return Err(CompileError::MissingBinary(out_bin));
        }
        let binary_bytes = fs::metadata(&out_bin)?.len();
        let warning_count = count_compiler_warnings(&diag);

        Ok(CompileArtifact {
            work_dir: work_dir.to_path_buf(),
            binary_path: out_bin,
            gate1_binary_path: None,
            compile_ms,
            binary_bytes,
            compiler_used: label,
            diagnostics: truncate_stderr(&diag, 800),
            budget_warnings: Vec::new(),
            warning_count,
            safety_guarantee: self.safety_label(backend, !allow_unsafe).into(),
        })
    }
}
