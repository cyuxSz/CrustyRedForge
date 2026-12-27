#![forbid(unsafe_code)]

//! The arena with a language model behind it.

use crate::ai_client::AiConfig;
use redforge_core::arena::{ArenaConfig, ArenaProgress, ArenaReport};
use redforge_core::contract::{Backend, Language};
use redforge_core::proposer::Proposer;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

/// Runs [`redforge_core::arena::run_arena`], asking the configured model for candidates and
/// repairs when it is live.
pub fn run_arena(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
) -> Result<ArenaReport, String> {
    run_arena_with_policy(cfg, ai_cfg, source_files, false)
}

/// [`run_arena`] that, when `allow_unsandboxed`, runs generated code in strict mode even if the
/// host cannot isolate it.
pub fn run_arena_with_policy(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    allow_unsandboxed: bool,
) -> Result<ArenaReport, String> {
    let never = AtomicBool::new(false);
    live(cfg, ai_cfg, source_files, allow_unsandboxed, &never, |_| {})
}

/// [`run_arena`] that reports its progress and can be stopped; see
/// [`redforge_core::arena::run_arena_cancellable`].
pub fn run_arena_cancellable(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    cancel: &AtomicBool,
    on_progress: impl Fn(ArenaProgress),
) -> Result<ArenaReport, String> {
    live(cfg, ai_cfg, source_files, false, cancel, on_progress)
}

fn live(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    allow_unsandboxed: bool,
    cancel: &AtomicBool,
    on_progress: impl Fn(ArenaProgress),
) -> Result<ArenaReport, String> {
    if source_files.is_empty() {
        if !ai_cfg.dry_run {
            redforge_core::sandbox::sandbox_status()
                .require_for_candidate(cfg.security_profile, allow_unsandboxed)?;
        }
        ai_cfg.validate_generation()?;
    }
    let proposer = ai_cfg.has_live_llm().then_some(ai_cfg as &dyn Proposer);
    let candidates_file = ai_cfg
        .candidates_file
        .as_deref()
        .filter(|_| !ai_cfg.dry_run);
    redforge_core::arena::run_arena_live(
        cfg,
        source_files,
        candidates_file,
        proposer,
        allow_unsandboxed,
        cancel,
        on_progress,
    )
}
