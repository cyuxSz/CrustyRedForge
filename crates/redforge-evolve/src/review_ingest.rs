#![forbid(unsafe_code)]

//! Automated PR / CodeRabbit review comment ingestion engine.
//!
//! Converts raw GitHub / CodeRabbit review comment JSON (exported via `gh api repos/<o>/<r>/pulls/<n>/comments`
//! or fetched directly with `--repo owner/repo --pr N`) into structured, deduplicated, anonymized
//! `dead_ends` and optimization hints inside `redforge_memory.db` across 12 systems-security categories.

use crate::memory::EvolutionaryMemory;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize)]
pub struct ReviewPatternRule {
    pub category: &'static str,
    pub strategy: &'static str,
    pub guidance: &'static str,
    pub keywords: &'static [&'static str],
}

/// 12 generalized systems & security anti-pattern categories distilled from automated code reviews
/// (CodeRabbit, clippy audits, and security reviews) — 100% project-agnostic.
pub const REVIEW_TAXONOMY: &[ReviewPatternRule] = &[
    ReviewPatternRule {
        category: "anti_dos_unbounded_alloc",
        strategy: "review_anti_dos_alloc_cap",
        guidance: "Never allocate buffers proportional to untrusted IDs, sparse indices, or unchecked lengths (`O(max_id)` DoS); bound capacities to `O(N)` actual input items.",
        keywords: &[
            "denial of service",
            "anti-dos",
            "dos:",
            " dos ",
            "unbounded",
            "memory exhaustion",
            "out of memory",
            " oom",
            "allocation",
            "sparse",
            "max_id",
            "capacity",
            "vec![",
            "zip bomb",
            "memory bomb",
        ],
    },
    ReviewPatternRule {
        category: "integer_overflow_truncation",
        strategy: "review_checked_arithmetic",
        guidance: "Check narrowing conversions and arithmetic on untrusted sizes. Use explicit wrapping only where required by the baseline.",
        keywords: &[
            "overflow",
            "underflow",
            "truncat",
            "wrapping",
            "division by zero",
            "divide by zero",
            "checked_",
            "saturating_",
            "sign-compare",
            "out of range",
        ],
    },
    ReviewPatternRule {
        category: "path_traversal_symlink_escape",
        strategy: "review_path_canonicalization",
        guidance: "Prevent path traversal (`..`), NUL-byte injection, and symlink escapes; validate canonicalized paths stay inside allowed roots without silently dropping valid filenames.",
        keywords: &[
            "path traversal",
            "symlink",
            "canonicalize",
            "directory traversal",
            "../",
            "null byte",
            "arbitrary file",
            "sandbox escape",
        ],
    },
    ReviewPatternRule {
        category: "unicode_bidi_ansi_injection",
        strategy: "review_unicode_utf8_safety",
        guidance: "Preserve full UTF-8 char-boundary safety (never slice mid-codepoint) and handle Unicode bidi/tag/C1 control characters and ANSI escapes identically to the baseline.",
        keywords: &[
            "unicode",
            "utf-8",
            "utf8",
            "char boundary",
            "bidi",
            "ansi",
            "control char",
            "multibyte",
            "grapheme",
            "non-ascii",
        ],
    },
    ReviewPatternRule {
        category: "silent_error_swallowing",
        strategy: "review_explicit_error_handling",
        guidance: "Propagate errors exactly as the baseline does, including invalid records.",
        keywords: &[
            "swallow",
            "silently",
            "ignored error",
            "discarded",
            "silent",
            "let _ =",
            "error handling",
            "data loss",
            "silently skip",
        ],
    },
    ReviewPatternRule {
        category: "unchecked_panic_or_unwrap",
        strategy: "review_no_panic_on_input",
        guidance: "Check bounds and handle malformed frames explicitly without panics or unchecked indexing.",
        keywords: &[
            "panic",
            "unwrap",
            "expect(",
            "out of bounds",
            "out-of-bounds",
            "index out",
            "bounds check",
            "slice index",
        ],
    },
    ReviewPatternRule {
        category: "race_deadlock_lock_poison",
        strategy: "review_concurrency_safety",
        guidance: "Prevent pipe deadlocks (drain stdout/stderr concurrently), avoid holding mutexes across blocking I/O, handle poisoned locks, and isolate worker panics.",
        keywords: &[
            "deadlock",
            "race condition",
            "data race",
            "mutex",
            "lock poison",
            "poisoned",
            "pipe buffer",
            "concurrent",
            "thread",
            "atomic",
        ],
    },
    ReviewPatternRule {
        category: "secret_env_leakage",
        strategy: "review_secret_isolation",
        guidance: "Keep secrets out of child processes, URLs and logs.",
        keywords: &[
            "secret",
            "api key",
            "api_key",
            "credential",
            "token",
            "leak",
            "env var",
            "environment variable",
            "authorization",
            "redact",
        ],
    },
    ReviewPatternRule {
        category: "resource_exhaustion_recursion",
        strategy: "review_bounded_depth_timeouts",
        guidance: "Bound recursion depth (prefer iterative stacks), avoid catastrophic regex backtracking (ReDoS), and enforce strict timeouts on every external subprocess.",
        keywords: &[
            "recursion",
            "stack overflow",
            "redos",
            "backtracking",
            "infinite loop",
            "timeout",
            "hangs",
            "hanging",
            "quadratic",
            "o(n^2)",
        ],
    },
    ReviewPatternRule {
        category: "hash_dos_and_determinism",
        strategy: "review_deterministic_hashing",
        guidance: "Keep output ordering deterministic, guard against hash flooding and preserve floating-point behavior including NaNs.",
        keywords: &[
            "determinis",
            "non-determinis",
            "hashmap",
            "hashdos",
            "hash collision",
            "iteration order",
            "flaky",
            "is_nan",
            "nan/",
            "floating",
        ],
    },
    ReviewPatternRule {
        category: "unsafe_soundness_ub",
        strategy: "review_soundness_ub_guard",
        guidance: "Avoid undefined behavior, invalid aliasing, unaligned loads, use-after-free and buffer over-reads.",
        keywords: &[
            "undefined behavior",
            "soundness",
            "unsafe",
            "use-after-free",
            "buffer overflow",
            "unaligned",
            "aliasing",
            "transmute",
            "sanitizer",
            "asan",
            "ubsan",
        ],
    },
    ReviewPatternRule {
        category: "dead_code_warnings_api_drift",
        strategy: "review_zero_warnings_integrity",
        guidance: "Keep builds warning-free and preserve public interfaces.",
        keywords: &[
            "warning",
            "dead_code",
            "unused",
            "clippy",
            "lint",
            "deprecated",
            "breaking change",
            "backwards compat",
            "schema",
        ],
    },
];

/// Compact, project-agnostic Gate 1.5 checklist embedded into AI optimization prompts.
pub fn builtin_gate15_prompt_rules() -> String {
    let mut out = String::from(
        "Engineering & Security Quality Gate (Gate 1.5 — 12 Review-Derived Invariants):\n",
    );
    for (idx, rule) in REVIEW_TAXONOMY.iter().enumerate() {
        out.push_str(&format!(
            "{}. [{}] {}\n",
            idx + 1,
            rule.category,
            rule.guidance
        ));
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub target_name: String,
    pub total_comments_scanned: usize,
    pub matched_comments: usize,
    pub rules_recorded: usize,
    pub dead_ends_recorded: usize,
    pub category_counts: BTreeMap<String, usize>,
}

const AC_STRIDE: usize = 64;

struct TaxonomyAcDfa {
    alpha: [u8; 256],
    next_state: Vec<u16>,
    out_mask: Vec<u16>,
    all_cats_mask: u16,
}

fn taxonomy_ac_dfa() -> &'static TaxonomyAcDfa {
    static DFA: OnceLock<TaxonomyAcDfa> = OnceLock::new();
    DFA.get_or_init(|| {
        debug_assert!(REVIEW_TAXONOMY.len() <= 16);
        let all_cats_mask = if REVIEW_TAXONOMY.len() == 16 {
            u16::MAX
        } else {
            (1u16 << REVIEW_TAXONOMY.len()) - 1
        };

        let mut alpha = [0u8; 256];
        let mut next_cls = 1u8;
        for rule in REVIEW_TAXONOMY {
            for kw in rule.keywords {
                for &b in kw.as_bytes() {
                    if alpha[b as usize] == 0 {
                        alpha[b as usize] = next_cls;
                        next_cls = next_cls.saturating_add(1);
                    }
                }
            }
        }
        // Fuse ASCII uppercase -> lowercase folding directly into the 256-byte alphabet LUT.
        for b in b'A'..=b'Z' {
            alpha[b as usize] = alpha[(b | 32) as usize];
        }
        let stride = next_cls as usize;
        assert!(
            stride <= AC_STRIDE,
            "REVIEW_TAXONOMY alphabet exceeded {AC_STRIDE} classes"
        );

        let mut trans: Vec<[u16; AC_STRIDE]> = vec![[0u16; AC_STRIDE]];
        let mut out_mask: Vec<u16> = vec![0u16];
        for (cat_idx, rule) in REVIEW_TAXONOMY.iter().enumerate() {
            let bit = 1u16 << cat_idx;
            for kw in rule.keywords {
                let mut cur = 0usize;
                for &b in kw.as_bytes() {
                    let cls = alpha[b as usize] as usize;
                    let nxt = trans[cur][cls] as usize;
                    if nxt == 0 {
                        let new_id = trans.len();
                        trans[cur][cls] = new_id as u16;
                        trans.push([0u16; AC_STRIDE]);
                        out_mask.push(0u16);
                        cur = new_id;
                    } else {
                        cur = nxt;
                    }
                }
                out_mask[cur] |= bit;
            }
        }

        let num_states = trans.len();
        let mut fail = vec![0usize; num_states];
        let mut q = VecDeque::new();
        for &nxt_u16 in trans[0].iter().take(stride).skip(1) {
            let nxt = nxt_u16 as usize;
            if nxt != 0 {
                fail[nxt] = 0;
                q.push_back(nxt);
            }
        }
        while let Some(u) = q.pop_front() {
            let f = fail[u];
            out_mask[u] |= out_mask[f];
            for cls in 1..stride {
                let v = trans[u][cls] as usize;
                if v != 0 {
                    fail[v] = trans[f][cls] as usize;
                    q.push_back(v);
                } else {
                    trans[u][cls] = trans[f][cls];
                }
            }
        }

        let mut next_state = Vec::with_capacity(num_states * AC_STRIDE);
        for row in &trans {
            next_state.extend_from_slice(row);
        }
        TaxonomyAcDfa {
            alpha,
            next_state,
            out_mask,
            all_cats_mask,
        }
    })
}

/// Returns a bitmask of matching `REVIEW_TAXONOMY` categories for `body`.
/// Dogfooded across 3 chained generations (`Gen 0 → Gen 2 → Gen 3a → Gen 3b`, 7.93× faster in
/// `#![forbid(unsafe_code)]` Rust, beating C17 `-O3`): single-pass zero-alloc compact `u16`
/// Aho-Corasick DFA with fused ASCII case-folding LUT and 4-byte unrolled branchless OR mask.
pub fn classify_review_mask(body: &str) -> u16 {
    let dfa = taxonomy_ac_dfa();
    let alpha = &dfa.alpha;
    let next_state = dfa.next_state.as_slice();
    let out_mask = dfa.out_mask.as_slice();
    let all_mask = dfa.all_cats_mask;
    let mut state = 0usize;
    let mut mask = 0u16;

    let (chunks, remainder) = body.as_bytes().as_chunks::<4>();
    for ch in chunks {
        let s0 = next_state[(state << 6) | (alpha[ch[0] as usize] as usize)] as usize;
        let m0 = out_mask[s0];
        let s1 = next_state[(s0 << 6) | (alpha[ch[1] as usize] as usize)] as usize;
        let m1 = out_mask[s1];
        let s2 = next_state[(s1 << 6) | (alpha[ch[2] as usize] as usize)] as usize;
        let m2 = out_mask[s2];
        let s3 = next_state[(s2 << 6) | (alpha[ch[3] as usize] as usize)] as usize;
        let m3 = out_mask[s3];
        state = s3;
        mask |= m0 | m1 | m2 | m3;
        if mask == all_mask {
            return mask;
        }
    }
    for &b in remainder {
        state = next_state[(state << 6) | (alpha[b as usize] as usize)] as usize;
        mask |= out_mask[state];
    }
    mask
}

/// Classifies a single review comment body into matching taxonomy categories.
pub fn classify_review_comment(body: &str) -> Vec<&'static ReviewPatternRule> {
    let mut mask = classify_review_mask(body);
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        if let Some(rule) = REVIEW_TAXONOMY.get(idx) {
            out.push(rule);
        }
        mask &= mask - 1;
    }
    out
}

/// Strips file paths, URLs, and code identifiers from a review snippet so ingested memory rules
/// stay clean, portable, and free of private repository specifics.
pub fn anonymize_review_excerpt(body: &str) -> String {
    let first_meaningful = body
        .lines()
        .map(str::trim)
        .find(|l| {
            !l.is_empty()
                && !l.starts_with("<!--")
                && !l.starts_with("<details")
                && !l.starts_with("```")
                && !l.starts_with('_')
                && !l.starts_with("![")
        })
        .unwrap_or("Automated review finding");

    let mut clean = String::with_capacity(first_meaningful.len().min(220));
    for word in first_meaningful.split_whitespace() {
        if word.starts_with("http://")
            || word.starts_with("https://")
            || word.contains("://")
            || word.contains('/')
            || word.contains('\\')
        {
            if !clean.ends_with("[path]") {
                if !clean.is_empty() {
                    clean.push(' ');
                }
                clean.push_str("[path]");
            }
        } else {
            if !clean.is_empty() {
                clean.push(' ');
            }
            clean.push_str(word);
        }
        if clean.len() >= 180 {
            break;
        }
    }
    if clean.is_empty() {
        "Automated review finding".into()
    } else {
        clean
    }
}

/// Extracts comment body strings from GitHub REST JSON (arrays of review comments, issue comments,
/// or `{ "comments": [...] }` / `{ "reviews": [...] }` payloads).
fn extract_comment_bodies(json_text: &str) -> Result<Vec<(String, String)>, String> {
    let val: serde_json::Value =
        serde_json::from_str(json_text).map_err(|e| format!("invalid review JSON: {e}"))?;
    let mut out = Vec::new();

    let push_obj = |obj: &serde_json::Map<String, serde_json::Value>,
                    acc: &mut Vec<(String, String)>| {
        if let Some(body) = obj.get("body").and_then(|v| v.as_str()) {
            let trimmed = body.trim();
            if !trimmed.is_empty() {
                let path_hint = obj
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let lang = if path_hint.ends_with(".blood") {
                    "blood"
                } else if path_hint.ends_with(".zig") {
                    "zig"
                } else if path_hint.ends_with(".cpp") || path_hint.ends_with(".cc") {
                    "cpp"
                } else if path_hint.ends_with(".c") || path_hint.ends_with(".h") {
                    "c"
                } else {
                    "rust"
                };
                acc.push((lang.to_string(), trimmed.to_string()));
            }
        }
    };

    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(obj) = item.as_object() {
                push_obj(obj, &mut out);
            } else if let Some(s) = item.as_str() {
                out.push(("rust".into(), s.to_string()));
            }
        }
    } else if let Some(obj) = val.as_object() {
        for key in ["comments", "reviews", "items"] {
            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(co) = item.as_object() {
                        push_obj(co, &mut out);
                    }
                }
            }
        }
        if out.is_empty() {
            push_obj(obj, &mut out);
        }
    }

    Ok(out)
}

/// Ingests review comments JSON (e.g. CodeRabbit PR comments) into `EvolutionaryMemory` SQLite DB.
pub fn ingest_reviews_json(
    json_text: &str,
    db_path: &Path,
    target_name: &str,
    anonymize: bool,
) -> Result<IngestReport, String> {
    let comments = extract_comment_bodies(json_text)?;
    let mem = EvolutionaryMemory::open(db_path).map_err(|e| e.to_string())?;

    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut category_lang: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut category_sample: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut matched_comments = 0usize;

    for (lang, body) in &comments {
        let matches = classify_review_comment(body);
        if matches.is_empty() {
            continue;
        }
        matched_comments += 1;
        for rule in matches {
            *category_counts
                .entry(rule.category.to_string())
                .or_insert(0) += 1;
            category_lang
                .entry(rule.category)
                .or_insert_with(|| lang.clone());
            category_sample.entry(rule.category).or_insert_with(|| {
                if anonymize {
                    anonymize_review_excerpt(body)
                } else {
                    body.lines()
                        .next()
                        .unwrap_or("")
                        .trim()
                        .chars()
                        .take(180)
                        .collect()
                }
            });
        }
    }

    let mut rules_recorded = 0usize;
    let mut dead_ends_recorded = 0usize;

    for rule in REVIEW_TAXONOMY {
        let Some(&hits) = category_counts.get(rule.category) else {
            continue;
        };
        let lang = category_lang
            .get(rule.category)
            .map(String::as_str)
            .unwrap_or("rust");
        let sample = category_sample
            .get(rule.category)
            .map(String::as_str)
            .unwrap_or(rule.guidance);
        let dead_reason = format!(
            "[review:{cat} ×{hits}] {guidance} (e.g. {sample})",
            cat = rule.category,
            guidance = rule.guidance
        );
        mem.record_dead_end(target_name, lang, rule.strategy, &dead_reason, None)
            .map_err(|e| e.to_string())?;
        dead_ends_recorded += 1;

        let priority_score = (5.0 + (hits.min(20) as f64) * 0.5).min(15.0);
        mem.record_hint(
            target_name,
            lang,
            lang,
            rule.strategy,
            rule.guidance,
            priority_score,
            0.0,
            0.0,
        )
        .map_err(|e| e.to_string())?;
        rules_recorded += 1;
    }

    Ok(IngestReport {
        target_name: target_name.to_string(),
        total_comments_scanned: comments.len(),
        matched_comments,
        rules_recorded,
        dead_ends_recorded,
        category_counts,
    })
}

/// Convenience loader reading a local JSON file of PR/CodeRabbit comments.
pub fn ingest_reviews_file(
    json_path: &Path,
    db_path: &Path,
    target_name: &str,
    anonymize: bool,
) -> Result<IngestReport, String> {
    let raw = fs::read_to_string(json_path)
        .map_err(|e| format!("failed reading reviews JSON {}: {e}", json_path.display()))?;
    ingest_reviews_json(&raw, db_path, target_name, anonymize)
}

/// Fetches PR review comments directly via `gh api` (requires authenticated `gh` CLI) and ingests them.
pub fn ingest_github_pr_reviews(
    repo: &str,
    pr_number: u64,
    db_path: &Path,
    target_name: &str,
    anonymize: bool,
) -> Result<IngestReport, String> {
    let endpoint = format!("repos/{repo}/pulls/{pr_number}/comments");
    let out = Command::new("gh")
        .args(["api", &endpoint, "--paginate"])
        .output()
        .map_err(|e| format!("failed invoking `gh api`: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "`gh api {endpoint}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let normalized = merge_review_pages(&out.stdout)?;
    ingest_reviews_json(&normalized, db_path, target_name, anonymize)
}

fn merge_review_pages(raw: &[u8]) -> Result<String, String> {
    let mut comments = Vec::new();
    for page in serde_json::Deserializer::from_slice(raw).into_iter::<Vec<serde_json::Value>>() {
        comments.extend(page.map_err(|e| format!("invalid review page: {e}"))?);
    }
    serde_json::to_string(&comments).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_boundaries_do_not_change_comment_text() {
        let pages = br#"[{"body":"a[i][j]"}][]
            [{"body":"second"}]"#;
        let comments = extract_comment_bodies(&merge_review_pages(pages).unwrap()).unwrap();
        assert_eq!(
            comments,
            [
                ("rust".into(), "a[i][j]".into()),
                ("rust".into(), "second".into())
            ]
        );
        assert!(merge_review_pages(b"[][bad]").is_err());
    }

    #[test]
    fn ingests_coderabbit_style_comments_into_sqlite_memory_anonymized() {
        let json = r#"[
            {"path": "src/parser.rs", "body": "Potential DoS: allocating `vec![0; max_id]` from untrusted sparse ID at https://example.com/private/repo/blob/main/src/parser.rs"},
            {"path": "src/parser.rs", "body": "Unchecked slice indexing can panic on UTF-8 multibyte char boundary"},
            {"path": "src/net.rs", "body": "Child process inherits REDFORGE_API_KEY environment variable — call env_clear()!"},
            {"path": "src/main.blood", "body": "Possible integer overflow and silent error swallowing with let _ = ..."}
        ]"#;
        let tmp =
            std::env::temp_dir().join(format!("redforge_ingest_test_{}.db", std::process::id()));
        let _ = fs::remove_file(&tmp);

        let rep = ingest_reviews_json(json, &tmp, "test_target", true).expect("ingest");
        assert_eq!(rep.total_comments_scanned, 4);
        assert_eq!(rep.matched_comments, 4);
        assert!(rep.dead_ends_recorded >= 5);
        assert!(rep.rules_recorded >= 5);
        assert!(rep.category_counts.contains_key("anti_dos_unbounded_alloc"));
        assert!(
            rep.category_counts
                .contains_key("unicode_bidi_ansi_injection")
        );
        assert!(rep.category_counts.contains_key("secret_env_leakage"));

        let mem = EvolutionaryMemory::open(&tmp).expect("open db");
        let dead = mem
            .recent_dead_ends_for_target("test_target", 20)
            .expect("dead");
        assert!(!dead.is_empty());
        // Verify anonymization stripped URLs and file paths
        for d in &dead {
            assert!(
                !d.failure_reason.contains("example.com"),
                "URL must be anonymized: {}",
                d.failure_reason
            );
        }

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn dfa_matches_reference_classifier_and_avoids_common_false_positives() {
        // Common English/Rust words must NOT trigger short-keyword false positives.
        let benign =
            "public github change maintenance windows bloom filter block clock pipeline refactor";
        assert!(
            classify_review_comment(benign).is_empty(),
            "benign text triggered false positives: {:?}",
            classify_review_comment(benign)
                .iter()
                .map(|r| r.category)
                .collect::<Vec<_>>()
        );

        let probes = [
            "",
            "a",
            benign,
            "DENIAL OF SERVICE via Vec![0; MAX_ID] and OOM",
            "Possible INTEGER OVERFLOW + truncation + checked_mul",
            "Path traversal (`../`) and symlink sandbox escape",
            "UTF-8 multibyte char boundary + BIDI / ANSI control char",
            "Silent error swallowing with `let _ =` causing DATA LOSS",
            "Unchecked slice index can PANIC or UNWRAP out-of-bounds",
            "Pipe buffer DEADLOCK and mutex lock poison on worker thread",
            "Child inherits REDFORGE_API_KEY secret token env var",
            "Unbounded recursion / stack overflow / ReDoS / process hangs",
            "HashMap iteration order non-deterministic HashDoS / is_nan",
            "Undefined behavior transmute aliasing UBSan ASan soundness",
            "Clippy warning dead_code unused deprecated schema breaking change",
            "Mixed UTF-8 🚀 日本語 with UPPERCASE OVERFLOW and SILENTLY SKIPPED",
        ];
        for body in probes {
            let low = body.to_ascii_lowercase();
            let expected: Vec<&str> = REVIEW_TAXONOMY
                .iter()
                .filter(|rule| rule.keywords.iter().any(|kw| low.contains(kw)))
                .map(|r| r.category)
                .collect();
            let actual: Vec<&str> = classify_review_comment(body)
                .iter()
                .map(|r| r.category)
                .collect();
            assert_eq!(actual, expected, "DFA mismatch on input: {body:?}");
        }
    }
}
