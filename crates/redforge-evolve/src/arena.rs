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
    if source_files.is_empty() {
        ai_cfg.validate_generation()?;
    }
    let proposer = ai_cfg.has_live_llm().then_some(ai_cfg as &dyn Proposer);
    redforge_core::arena::run_arena(
        cfg,
        source_files,
        ai_cfg.candidates_file.as_deref(),
        proposer,
    )
}
