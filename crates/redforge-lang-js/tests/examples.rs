#![forbid(unsafe_code)]

//! These tests need Node and fail without it: skipping them would hide that JavaScript never ran.

use redforge_core::duel::Verdict;
use redforge_lang_js::{JsConfig, JsReport, run};
use std::path::PathBuf;

fn compare(example: &str, candidate: &str) -> JsReport {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/javascript")
        .join(example);
    run(&JsConfig {
        original: dir.join("original.mjs"),
        candidates: vec![dir.join(candidate)],
        cases: dir.join("cases.json"),
        rounds: 9,
        timeout_ms: 60_000,
        seed: 1,
    })
    .expect("JavaScript must run")
}

#[test]
fn keeping_folded_documents_makes_searching_faster_and_stays_readable() {
    let report = compare("search_documents", "candidate.mjs");
    let timing = report.entries[0].timing.as_ref().expect("verified");
    assert!(report.checks > 300);
    assert!(timing.warm.low > 1.5, "{}", report.to_markdown());
    assert!(report.winner.is_some(), "{}", report.to_markdown());
}

#[test]
fn a_cache_that_misses_edits_is_rejected() {
    let report = compare("search_documents", "stale_cache.mjs");
    let error = report.entries[0].error.as_deref().unwrap_or_default();
    assert!(error.contains("its answers differ"), "{error}");
    assert_eq!(report.winner, None);
}

#[test]
fn a_version_that_only_looks_faster_does_not_win() {
    let report = compare("fold_accents", "only_not_ascii.mjs");
    assert_eq!(report.entries[0].error, None);
    assert_eq!(report.winner, None, "{}", report.to_markdown());
}

#[test]
fn a_function_does_not_beat_itself() {
    let report = compare("fold_accents", "original.mjs");
    let timing = report.entries[0].timing.as_ref().expect("verified");
    assert_eq!(timing.verdict, Verdict::Tie, "{}", report.to_markdown());
    assert_eq!(report.winner, None);
}
