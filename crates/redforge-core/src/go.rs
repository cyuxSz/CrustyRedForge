#![forbid(unsafe_code)]

//! Go candidates, built with the official toolchain and nothing from the network.

use crate::adapters::LanguageAdapter;
use crate::compiler::{
    CompileArtifact, CompileError, ToolchainStatus, count_compiler_warnings, strip_secret_env_vars,
    truncate_stderr,
};
use crate::contract::{Backend, Language};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

pub(crate) struct GoAdapter;

impl LanguageAdapter for GoAdapter {
    fn language(&self) -> Language {
        Language::Go
    }

    fn default_backend(&self, _tc: &ToolchainStatus) -> Backend {
        Backend::Go
    }

    fn allowed_backends(&self) -> &'static [Backend] {
        &[Backend::Go]
    }

    fn is_available(&self, tc: &ToolchainStatus) -> bool {
        tc.go_available
    }

    /// The Go runtime reserves far more address space than it uses.
    fn needs_relaxed_as_limit(&self, _strict: bool) -> bool {
        true
    }

    fn safety_label(&self, _backend: Backend, strict: bool) -> &'static str {
        if strict {
            "go-memory-safe"
        } else {
            "go-unsafe-allowed"
        }
    }

    fn prompt_rules(&self) -> &'static str {
        "Go: one `package main` file with standard library imports only (bufio, bytes, encoding/binary, io, math/bits, os, slices, strconv, strings, unicode). From `os` use only Stdin, Stdout, Stderr and Exit. No renamed imports, cgo, `unsafe` or `//go:` directives. Reuse buffers across frames so the garbage collector has nothing to do."
    }

    fn compile(
        &self,
        work_dir: &Path,
        crate_name: &str,
        _backend: Backend,
        source_code: &str,
        tc: &ToolchainStatus,
        allow_unsafe: bool,
    ) -> Result<CompileArtifact, CompileError> {
        fs::create_dir_all(work_dir.join("src"))?;
        fs::write(work_dir.join("src/main.go"), source_code)?;
        let out_bin = work_dir.join(crate_name);

        let mut cmd = Command::new("go");
        cmd.current_dir(work_dir)
            .args(["build", "-trimpath", "-ldflags=-s -w", "-o"])
            .arg(&out_bin)
            .arg("src/main.go")
            // Ignore the user's Go settings, use only this toolchain and never download.
            .env("GOENV", "off")
            .env("GOFLAGS", "")
            .env("GOWORK", "off")
            .env("GOTOOLCHAIN", "local")
            .env("GOPROXY", "off")
            .env("CGO_ENABLED", "0");
        strip_secret_env_vars(&mut cmd);
        let started = Instant::now();
        let out = cmd.output()?;
        let compile_ms = started.elapsed().as_secs_f64() * 1000.0;
        let diagnostics = String::from_utf8_lossy(&out.stderr);
        let label = tc
            .go_version
            .as_deref()
            .and_then(|v| v.split_whitespace().find_map(|w| w.strip_prefix("go1")))
            .map_or_else(|| "go".to_string(), |minor| format!("go-1{minor}"));
        if !out.status.success() {
            return Err(CompileError::BuildFailed {
                compiler: label,
                stderr: truncate_stderr(&diagnostics, 2500),
            });
        }
        if !out_bin.exists() {
            return Err(CompileError::MissingBinary(out_bin));
        }
        Ok(CompileArtifact {
            work_dir: work_dir.to_path_buf(),
            binary_bytes: fs::metadata(&out_bin)?.len(),
            binary_path: out_bin,
            gate1_binary_path: None,
            compile_ms,
            compiler_used: label,
            warning_count: count_compiler_warnings(&diagnostics),
            diagnostics: truncate_stderr(&diagnostics, 800),
            budget_warnings: Vec::new(),
            safety_guarantee: self.safety_label(Backend::Go, !allow_unsafe).into(),
        })
    }
}
