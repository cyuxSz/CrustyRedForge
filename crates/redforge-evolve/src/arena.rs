#![forbid(unsafe_code)]

//! The arena with a language model behind it.

use crate::ai_client::AiConfig;
use redforge_core::arena::{ArenaConfig, ArenaReport};
use redforge_core::contract::{Backend, Language};
use redforge_core::proposer::Proposer;
use std::path::PathBuf;

/// Runs [`redforge_core::arena::run_arena`], asking the configured model for candidates and
/// repairs when it is live.
pub fn run_arena(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
) -> Result<ArenaReport, String> {
    run_arena_with_policy(cfg, ai_cfg, source_files, false)
}

pub fn run_arena_with_policy(
    cfg: &ArenaConfig,
    ai_cfg: &AiConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    allow_unsandboxed: bool,
) -> Result<ArenaReport, String> {
    if source_files.is_empty() {
        if !ai_cfg.dry_run {
            redforge_core::sandbox::sandbox_status()
                .require_for_candidate(cfg.security_profile, allow_unsandboxed)?;
        }
        ai_cfg.validate_generation()?;
    }
    let proposer = ai_cfg.has_live_llm().then_some(ai_cfg as &dyn Proposer);
    redforge_core::arena::run_arena_with_policy(
        cfg,
        source_files,
        if ai_cfg.dry_run {
            None
        } else {
            ai_cfg.candidates_file.as_deref()
        },
        proposer,
        allow_unsandboxed,
    )
}
