#![forbid(unsafe_code)]

use crate::ai_client::AiConfig;
use crate::arena::run_arena_with_policy;
use crate::loop_engine::{LoopConfig, run_evolution_with_policy};
use crate::memory::EvolutionaryMemory;
use koval_core::adapters::adapter_for;
use koval_core::arena::ArenaConfig;
use koval_core::budget::{
    Budget, DEFAULT_LARGER_PCT, DEFAULT_MORE_MEMORY_PCT, Mark, mark_is_outside,
};
use koval_core::compiler::{ToolchainStatus, clean_workspace, compile_candidate_with_toolchain};
use koval_core::contract::{Backend, CandidateProposal, Language, validate_candidate};
use koval_core::corpus::{Corpus, CorpusConfig, CorpusProfile};
use koval_core::defaults;
use koval_core::duel::DuelGround;
use koval_core::goal::{Goal, Request};
use koval_core::hotspots::find_hotspots;
use koval_core::installer;
use koval_core::oracle::{BaselineOracle, ScoreWeights, sha256_hex};
use koval_core::picture::PictureLimits;
use koval_core::program::{Case, ProgramConfig, Tolerance, compare_programs};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static MCP_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

struct CachedOracle {
    base_lang: Language,
    corpus: Corpus,
    oracle: BaselineOracle,
}

#[derive(Default)]
pub struct McpServerState {
    /// Keyed by everything that changes how the original is built or measured.
    oracle_cache: HashMap<String, CachedOracle>,
    toolchain: Option<ToolchainStatus>,
    /// Installations already described to the caller, the only ones it can confirm.
    shown_plans: Vec<&'static str>,
    pub cache_hits: u64,
}

impl McpServerState {
    fn toolchain(&mut self) -> ToolchainStatus {
        self.toolchain
            .get_or_insert_with(ToolchainStatus::detect)
            .clone()
    }
}

/// JSON-RPC 2.0 Model Context Protocol (MCP) stdio server with full SQLite memory persistence.
/// Allows Antigravity, Gemini CLI, or Claude Code to run bit-exact multi-language evaluations directly.
pub fn run_mcp_stdio_server(default_db: PathBuf) -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut state = McpServerState::default();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(resp) = handle_jsonrpc_line(&line, &default_db, &mut state) {
            writeln!(stdout, "{resp}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Processes a single JSON-RPC 2.0 line. Returns `None` for notifications (no `"id"` field)
/// in strict compliance with the JSON-RPC 2.0 specification.
pub fn handle_jsonrpc_line(
    line: &str,
    default_db: &Path,
    state: &mut McpServerState,
) -> Option<Value> {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            }));
        }
    };

    if req["jsonrpc"] != "2.0"
        || !req["method"].is_string()
        || !(req["id"].is_null() || req["id"].is_number() || req["id"].is_string())
    {
        return Some(
            json!({"jsonrpc":"2.0", "id":null, "error":{"code":-32600, "message":"Invalid Request"}}),
        );
    }
    // JSON-RPC 2.0: any incoming message without an `id` field is a notification and MUST NOT receive a response.
    let id = req.get("id")?.clone();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let invalid_params = |message: &str| {
        Some(json!({
            "jsonrpc": "2.0", "id": id, "error": {"code": -32602, "message": message}
        }))
    };
    if !params.is_object() {
        return invalid_params("Expected named parameters");
    }
    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "koval-mcp", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": &*TOOLS
            }
        }),
        "tools/call" => {
            let Some(tool_name) = params["name"].as_str() else {
                return invalid_params("Missing tool name");
            };
            // Clients set up before the rename still ask for `redforge_*`.
            let renamed = tool_name
                .strip_prefix("redforge_")
                .map(|rest| format!("koval_{rest}"));
            let tool_name = renamed.as_deref().unwrap_or(tool_name);
            let Some(tool) = TOOLS.as_array()?.iter().find(|t| t["name"] == tool_name) else {
                return invalid_params("Unknown tool");
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !args.is_object() {
                return invalid_params("Expected an arguments object");
            }
            let outcome = validate_arguments(&args, &tool["inputSchema"])
                .and_then(|()| dispatch_tool(tool_name, &args, default_db, state));
            let is_error = outcome.is_err();
            let mut result_val = outcome.unwrap_or_else(|e| json!({ "error": e }));
            if matches!(
                tool_name,
                "koval_run_evolve"
                    | "koval_run_arena"
                    | "koval_evaluate_candidate"
                    | "koval_compare_javascript"
                    | "koval_gate25_sweep"
            ) {
                let status = koval_core::sandbox::sandbox_status();
                result_val["sandbox"] = status.label.into();
                result_val["sandbox_warning"] = json!(status.warning);
            }
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "isError": is_error,
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&result_val).unwrap_or_default() }]
                }
            })
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {method}") }
        }),
    };

    Some(resp)
}

static TOOLS: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    let mut tools = json!([
        {
            "name": "koval_doctor",
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false },
            "description": "Detect installed Rust/Cargo, Forge, Blood, Zig, Clang/GCC, Go, Rattle, perf, GNU time, and Windows RSS support.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "koval_evaluate_candidate",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false },
            "description": "Compile a Rust, Blood, Zig, C, C++, Go, or Rattle candidate, verify bit-for-bit (the extra checks of strict mode depend on the language: ASan+UBSan for C and C++, ReleaseSafe for Zig, while Go relies on its own memory safety), benchmark it, and persist results to SQLite memory.",
            "inputSchema": {
                "type": "object",
                "required": ["baseline_path", "candidate_code", "language", "backend"],
                "properties": {
                    "corpus_dir": { "type": "string" },
                    "corpus_profile": { "type": "string", "enum": ["standard", "security", "stress"], "default": "standard" },
                    "bench_runs": { "type": "integer", "minimum": 1, "default": defaults::BENCH_RUNS },
                    "timeout_ms": { "type": "integer", "minimum": 1, "default": defaults::TIMEOUT_MS },
                    "baseline_path": { "type": "string" },
                    "allow_unsandboxed": { "type": "boolean", "default": false, "description": "Allow trusted code to run without bubblewrap." },
                    "candidate_code": { "type": "string" },
                    "language": { "type": "string", "enum": ["rust", "blood", "zig", "c", "cpp", "rattle", "go"] },
                    "backend": { "type": "string", "enum": ["forge", "llvm", "blood", "zig-safe", "zig-fast", "clang", "gcc", "rattle-proved", "rattle-unproved", "go"] },
                    "target_name": { "type": "string", "default": "mcp_kernel" },
                    "strategy": { "type": "string", "default": "mcp_candidate" },
                    "hypothesis": { "type": "string", "default": "Agent-proposed optimization via MCP" },
                    "security_profile": { "type": "string", "enum": ["strict", "relaxed"], "default": "strict" },
                    "bench_scale": { "type": "integer", "minimum": 1, "default": defaults::BENCH_SCALE },
                    "db_path": { "type": "string" },
                    "record_memory": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "koval_run_evolve",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Run a multi-generation evolutionary cycle across selected languages with rolling build GC and per-language tokenomics.",
            "inputSchema": {
                "type": "object",
                "required": ["target_path"],
                "properties": {
                    "target_path": { "type": "string" },
                    "target_name": { "type": "string", "default": "mcp_evolve" },
                    "allow_unsandboxed": { "type": "boolean", "default": false, "description": "Allow trusted code to run without bubblewrap." },
                    "generations": { "type": "integer", "minimum": 1, "default": defaults::GENERATIONS },
                    "beam_width": { "type": "integer", "minimum": 1, "default": defaults::BEAM_WIDTH },
                    "bench_runs": { "type": "integer", "minimum": 1, "default": defaults::BENCH_RUNS },
                    "timeout_ms": { "type": "integer", "minimum": 1, "default": defaults::TIMEOUT_MS },
                    "dry_run": { "type": "boolean", "default": true, "description": "Use the built-in example candidates instead of calling a model." },
                    "persistent": { "type": "boolean", "default": false },
                    "security_profile": { "type": "string", "enum": ["strict", "relaxed"], "default": "strict" },
                    "output_lang": { "type": "string", "enum": ["auto", "rust", "blood", "zig", "c", "cpp", "rattle", "go"], "default": "auto" },
                    "explore_languages": { "type": "array", "items": { "type": "string", "enum": ["rust", "blood", "zig", "c", "cpp", "rattle", "go"] } },
                    "corpus_dir": { "type": "string" },
                    "corpus_profile": { "type": "string", "enum": ["standard", "security", "stress"], "default": "standard" },
                    "gc_keep_window": { "type": "integer", "minimum": 1, "default": defaults::KEEP_GENERATIONS },
                    "bench_scale": { "type": "integer", "minimum": 1, "default": defaults::BENCH_SCALE },
                    "max_repairs": { "type": "integer", "minimum": 0, "default": defaults::MAX_REPAIRS },
                    "candidates_file": { "type": "string" },
                    "db_path": { "type": "string" }
                }
            }
        },
        {
            "name": "koval_run_arena",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Run a multi-language empirical benchmark & token-economics arena comparing Rust, Blood, Zig, C, C++, Go, and Rattle against one immutable SHA-256 oracle.",
            "inputSchema": {
                "type": "object",
                "required": ["target_path"],
                "properties": {
                    "target_path": { "type": "string" },
                    "target_name": { "type": "string", "default": "mcp_arena" },
                    "allow_unsandboxed": { "type": "boolean", "default": false, "description": "Allow trusted code to run without bubblewrap." },
                    "max_repairs": { "type": "integer", "minimum": 0, "default": defaults::MAX_REPAIRS },
                    "languages": { "type": "array", "items": { "type": "string", "enum": ["rust", "blood", "zig", "c", "cpp", "rattle", "go"] } },
                    "security_profile": { "type": "string", "enum": ["strict", "relaxed"], "default": "strict" },
                    "corpus_dir": { "type": "string" },
                    "corpus_profile": { "type": "string", "enum": ["standard", "security", "stress"], "default": "standard" },
                    "bench_runs": { "type": "integer", "minimum": 1, "default": defaults::BENCH_RUNS },
                    "timeout_ms": { "type": "integer", "minimum": 1, "default": defaults::TIMEOUT_MS },
                    "bench_scale": { "type": "integer", "minimum": 1, "default": defaults::BENCH_SCALE },
                    "candidates_file": { "type": "string" },
                    "dry_run": { "type": "boolean", "default": true, "description": "Use the built-in example candidates instead of calling a model." }
                }
            }
        },
        {
            "name": "koval_modules",
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false },
            "description": "List every language and optional module: what is installed, what is missing and how to get it. Downloads nothing.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "koval_setup",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Install missing compilers from their official sources, checked by SHA-256. The first call only shows the source, size, digest and folder of each one. Show that to the user and call again with confirm: true only if they agree.",
            "inputSchema": {
                "type": "object",
                "required": ["languages"],
                "properties": {
                    "languages": { "type": "array", "minItems": 1, "items": { "type": "string" } },
                    "confirm": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "koval_compare_programs",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Compare two builds of any program: same output and files first, then time, startup, memory and size. Both run without a sandbox, so it needs allow_unsandboxed and programs the user trusts.",
            "inputSchema": {
                "type": "object",
                "required": ["before_path", "after_path", "allow_unsandboxed"],
                "properties": {
                    "before_path": { "type": "string", "description": "The program as it is today" },
                    "after_path": { "type": "string", "description": "The version to compare with it" },
                    "allow_unsandboxed": { "type": "boolean", "description": "Has to be true: both programs run as they are." },
                    "args": { "type": "array", "items": { "type": "string" }, "description": "Arguments of both" },
                    "stdin_path": { "type": "string", "description": "File both get as their standard input" },
                    "files_path": { "type": "string", "description": "Folder they need. Every run starts in a new copy of it" },
                    "outputs": { "type": "array", "items": { "type": "string" }, "description": "Files they write that have to be the same, relative to that folder" },
                    "startup_args": { "type": "array", "items": { "type": "string" }, "description": "Arguments of a run that only starts, for example --version" },
                    "tolerance": { "type": "number", "minimum": 0, "description": "Largest difference between numbers in text: absolute up to 1, relative above" },
                    "byte_tolerance": { "type": "integer", "minimum": 0, "description": "Largest difference between bytes, for raw data" },
                    "picture_max": { "type": "number", "minimum": 0, "maximum": 255, "description": "Largest difference between the colors of PNG, PPM and PGM pictures. With 0 only their compression may change" },
                    "picture_average": { "type": "number", "minimum": 0, "maximum": 255, "description": "Largest average difference of the pictures. It needs picture_max" },
                    "rounds": { "type": "integer", "minimum": 1, "default": defaults::PROGRAM_ROUNDS },
                    "timeout_ms": { "type": "integer", "minimum": 250, "default": defaults::PROGRAM_TIMEOUT_MS }
                }
            }
        },
        {
            "name": "koval_budget",
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": true },
            "description": "Save a mark of the size, memory and time of a program, or check a new build against it. It runs without a sandbox, so it needs allow_unsandboxed and a program the user trusts.",
            "inputSchema": {
                "type": "object",
                "required": ["program_path", "mark_path", "allow_unsandboxed"],
                "properties": {
                    "program_path": { "type": "string" },
                    "mark_path": { "type": "string", "description": "File with the mark" },
                    "save": { "type": "boolean", "default": false, "description": "Replace the mark with what the program needs now, instead of checking it" },
                    "restart": { "type": "boolean", "default": false, "description": "With save, also forget the first mark. Every check compares with it too, so small increases add up. Only if the user accepts the growth" },
                    "allow_unsandboxed": { "type": "boolean", "description": "Has to be true: the program runs as it is." },
                    "max_larger": { "type": "number", "minimum": 0, "default": DEFAULT_LARGER_PCT, "description": "Most size it may add, in percent" },
                    "max_more_memory": { "type": "number", "minimum": 0, "default": DEFAULT_MORE_MEMORY_PCT, "description": "Most memory it may add, in percent" },
                    "max_slower": { "type": "number", "minimum": 0, "description": "Most time it may add, in percent. Without it time does not count" },
                    "args": { "type": "array", "items": { "type": "string" }, "description": "Arguments of the program" },
                    "stdin_path": { "type": "string", "description": "File it gets as its standard input" },
                    "files_path": { "type": "string", "description": "Folder it needs. Every run starts in a new copy of it" },
                    "outputs": { "type": "array", "items": { "type": "string" }, "description": "Files it has to write, relative to that folder" },
                    "rounds": { "type": "integer", "minimum": 1, "default": defaults::PROGRAM_ROUNDS },
                    "timeout_ms": { "type": "integer", "minimum": 250, "default": defaults::PROGRAM_TIMEOUT_MS }
                }
            }
        },
        {
            "name": "koval_hotspots",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Show which functions of a program take the most work, memory and size, and the most each could save. Work and memory need Linux with Valgrind. It runs without a sandbox, so it needs allow_unsandboxed and a program the user trusts.",
            "inputSchema": {
                "type": "object",
                "required": ["program_path", "allow_unsandboxed"],
                "properties": {
                    "program_path": { "type": "string", "description": "Built with optimizations and with symbols" },
                    "allow_unsandboxed": { "type": "boolean", "description": "Has to be true: the program runs as it is." },
                    "top": { "type": "integer", "minimum": 1, "default": 10, "description": "Functions to show for each measure" },
                    "args": { "type": "array", "items": { "type": "string" }, "description": "Arguments of the program" },
                    "stdin_path": { "type": "string", "description": "File it gets as its standard input" },
                    "files_path": { "type": "string", "description": "Folder it needs. Every run starts in a new copy of it" },
                    "timeout_ms": { "type": "integer", "minimum": 250, "default": defaults::PROGRAM_TIMEOUT_MS, "description": "Longest the normal run may take" },
                    "valgrind_timeout_ms": { "type": "integer", "minimum": 250, "default": defaults::VALGRIND_TIMEOUT_MS, "description": "Longest each of the two runs under Valgrind may take. The call does not return before they end" }
                }
            }
        },
        {
            "name": "koval_compare_javascript",
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false },
            "description": "Experimental: check that JavaScript candidates answer like the original function, time them in pairs and reward the ones that stay readable. Needs Node 22.13 or newer.",
            "inputSchema": {
                "type": "object",
                "required": ["original_path", "candidate_paths", "cases_path"],
                "properties": {
                    "original_path": { "type": "string", "description": "File whose default export is the function as it is today" },
                    "candidate_paths": { "type": "array", "minItems": 1, "items": { "type": "string" } },
                    "cases_path": { "type": "string", "description": "JSON file with the arguments of each call" },
                    "rounds": { "type": "integer", "minimum": 1, "default": defaults::JS_ROUNDS },
                    "timeout_ms": { "type": "integer", "minimum": 1, "default": defaults::JS_TIMEOUT_MS },
                    "seed": { "type": "integer", "minimum": 0, "default": 1 }
                }
            }
        },
        {
            "name": "koval_clean_workspace",
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false },
            "description": "Safely reclaim disk space from temporary candidate builds and .shared_target without touching original source files or SQLite memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workdir": { "type": "string", "default": ".koval_mcp_tmp" },
                    "keep_shared_cache": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "koval_record_rule",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false },
            "description": "Save an unverified optimization hint in SQLite.",
            "inputSchema": {
                "type": "object",
                "required": ["target_name", "from_lang", "to_lang", "strategy", "hypothesis", "score_delta"],
                "properties": {
                    "target_name": { "type": "string" },
                    "from_lang": { "type": "string" },
                    "to_lang": { "type": "string" },
                    "strategy": { "type": "string" },
                    "hypothesis": { "type": "string" },
                    "score_delta": { "type": "number" },
                    "latency_delta_pct": { "type": "number", "default": 0.0 },
                    "rss_delta_pct": { "type": "number", "default": 0.0 },
                    "db_path": { "type": "string" }
                }
            }
        },
        {
            "name": "koval_query_memory",
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false },
            "description": "Read top verified optimization rules and known dead ends from SQLite evolutionary memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "db_path": { "type": "string" },
                    "limit": { "type": "integer", "default": 10 }
                }
            }
        },
        {
            "name": "koval_ingest_reviews",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": true },
            "description": "Ingest PR / CodeRabbit review comments (from JSON string, file path, or GitHub PR via `gh`) into SQLite dead ends and hints across 12 security/systems categories (anonymized by default).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "reviews_json": { "type": "string", "description": "Raw JSON array/object of PR review comments" },
                    "file_path": { "type": "string", "description": "Path to exported PR review comments JSON file" },
                    "repo": { "type": "string", "description": "GitHub owner/repo (used with pr_number via gh api)" },
                    "pr_number": { "type": "integer", "minimum": 1, "description": "PR number to fetch comments from via gh api" },
                    "target_name": { "type": "string", "default": "global" },
                    "anonymize": { "type": "boolean", "default": true },
                    "db_path": { "type": "string" }
                }
            }
        },
        {
            "name": "koval_gate25_sweep",
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false },
            "description": "Gate 2.5: Run automated Rust compiler flag & 2-stage PGO recompilation sweep (default_release, one option at a time: target_cpu_native, lto_fat, panic_abort, pgo; then the winners combined) with strict bit-exact SHA-256 re-verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_path": { "type": "string", "description": "Path to Rust champion source file" },
                    "target_name": { "type": "string", "default": "gate25_target" },
                    "security_profile": { "type": "string", "enum": ["strict", "relaxed"], "default": "strict" },
                    "corpus_dir": { "type": "string" },
                    "corpus_profile": { "type": "string", "enum": ["standard", "security", "stress"], "default": "standard" },
                    "bench_runs": { "type": "integer", "minimum": 1, "default": defaults::BENCH_RUNS },
                    "timeout_ms": { "type": "integer", "minimum": 1, "default": defaults::TIMEOUT_MS },
                    "bench_scale": { "type": "integer", "minimum": 1, "default": defaults::BENCH_SCALE },
                    "enable_pgo": { "type": "boolean", "default": true }
                },
                "required": ["source_path"]
            }
        }
    ]);
    add_goal_options(&mut tools);
    tools
});

fn valid_argument(value: &Value, schema: &Value) -> bool {
    if let Some(choices) = schema["enum"].as_array() {
        return choices.contains(value);
    }
    match schema["type"].as_str() {
        Some("string") => value.is_string(),
        Some("boolean") => value.is_boolean(),
        Some("number") => value.is_number(),
        Some("integer") => value
            .as_u64()
            .is_some_and(|v| v >= schema["minimum"].as_u64().unwrap_or(0)),
        Some("array") => value.as_array().is_some_and(|items| {
            items.len() >= schema["minItems"].as_u64().unwrap_or(0) as usize
                && items
                    .iter()
                    .all(|item| valid_argument(item, &schema["items"]))
        }),
        _ => false,
    }
}

fn validate_arguments(args: &Value, schema: &Value) -> Result<(), String> {
    if let Some(required) = schema["required"].as_array() {
        for key in required.iter().filter_map(Value::as_str) {
            if args.get(key).is_none() {
                return Err(format!("missing {key}"));
            }
        }
    }
    if let Some(properties) = schema["properties"].as_object() {
        for (key, spec) in properties {
            if let Some(value) = args.get(key)
                && (!valid_argument(value, spec)
                    || (matches!(
                        key.as_str(),
                        "generations" | "max_repairs" | "gc_keep_window"
                    ) && value.as_u64().is_some_and(|v| v > u64::from(u32::MAX))))
            {
                return Err(format!("invalid {key}"));
            }
        }
    }
    Ok(())
}

fn list_modules(tc: &ToolchainStatus) -> Value {
    let toolchains: Vec<Value> = installer::toolchains()
        .iter()
        .map(|tool| {
            let installed = tool.installed_version(tc);
            let how = match (&installed, tool.plan()) {
                (Some(_), _) => None,
                (None, Ok(_)) => Some(format!("koval_setup with languages: [\"{}\"]", tool.id)),
                (None, Err(how)) => Some(how),
            };
            json!({
                "id": tool.id,
                "name": tool.name,
                "needed_for": tool.needed_for,
                "installed": installed,
                "how_to_install": how
            })
        })
        .collect();
    json!({ "toolchains": toolchains, "javascript_in_this_build": cfg!(feature = "js") })
}

/// Describes the installations asked for. Only the ones a previous call described are carried out,
/// and only with `confirm`, so nobody gets a download they have not seen.
fn setup(args: &Value, state: &mut McpServerState) -> Result<Value, String> {
    let names: Vec<&str> = args
        .get("languages")
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if names.is_empty() {
        return Err("missing languages".into());
    }
    let tc = state.toolchain();
    let mut already = Vec::new();
    let mut plans: Vec<installer::Plan> = Vec::new();
    for name in names {
        let tool = installer::find(name).ok_or_else(|| {
            format!("unknown language `{name}`; koval_modules lists the ones available")
        })?;
        if let Some(version) = tool.installed_version(&tc) {
            already.push(json!({ "id": tool.id, "version": version }));
        } else if !plans.iter().any(|p| p.toolchain.id == tool.id) {
            plans.push(tool.plan()?);
        }
    }
    let confirmed = args.get("confirm").and_then(Value::as_bool) == Some(true)
        && plans
            .iter()
            .all(|p| state.shown_plans.contains(&p.toolchain.id));
    if plans.is_empty() || !confirmed {
        state
            .shown_plans
            .extend(plans.iter().map(|p| p.toolchain.id));
        let plan: Vec<String> = plans.iter().map(installer::Plan::describe).collect();
        return Ok(json!({
            "already_installed": already,
            "would_install": plan,
            "downloaded": false,
            "next": if plans.is_empty() { "nothing to install" }
                else { "show this to the user; call again with confirm: true only if they agree" }
        }));
    }
    let mut installed = Vec::new();
    for plan in &plans {
        // Whatever happens next, the versions seen before are out of date.
        state.toolchain = None;
        installer::install(plan).map_err(|e| {
            format!(
                "{}: {e}. Installed before it: {installed:?}",
                plan.toolchain.name
            )
        })?;
        installed.push(plan.toolchain.id);
    }
    let bins: Vec<PathBuf> = plans.iter().map(installer::Plan::bin_dir).collect();
    Ok(json!({
        "already_installed": already,
        "installed": installed,
        "downloaded": true,
        "next": "add these folders to PATH and start the server again",
        "path": bins
    }))
}

fn texts(args: &Value, key: &str) -> Vec<String> {
    let list = args[key].as_array().into_iter().flatten();
    list.filter_map(Value::as_str).map(str::to_owned).collect()
}

fn program_case(args: &Value) -> Case {
    let path = |key: &str| args[key].as_str().map(PathBuf::from);
    Case {
        args: texts(args, "args"),
        stdin: path("stdin_path"),
        files: path("files_path"),
        outputs: texts(args, "outputs")
            .into_iter()
            .map(PathBuf::from)
            .collect(),
        pass_env: Vec::new(),
        timeout_ms: args["timeout_ms"]
            .as_u64()
            .unwrap_or(defaults::PROGRAM_TIMEOUT_MS),
    }
}

fn require_unsandboxed(args: &Value) -> Result<(), String> {
    if args["allow_unsandboxed"] == true {
        return Ok(());
    }
    Err(
        "this runs programs without a sandbox: ask the user, then set allow_unsandboxed to true"
            .into(),
    )
}

fn program_budget(args: &Value) -> Result<Value, String> {
    require_unsandboxed(args)?;
    let path = |key: &str| PathBuf::from(args[key].as_str().unwrap_or_default());
    let mark = path("mark_path");
    let save = args["save"] == true;
    let old = (!save).then(|| Mark::load(&mark)).transpose()?;
    let rounds = count(args, "rounds", defaults::PROGRAM_ROUNDS);
    let case = program_case(args);
    mark_is_outside(&mark, &case)?;
    let mut now = Mark::take(&path("program_path"), &case, rounds)?;
    let Some(old) = old else {
        now.save(&mark, args["restart"] == true)?;
        return Ok(json!({ "saved": now }));
    };
    let budget = Budget {
        larger: args["max_larger"].as_f64().unwrap_or(DEFAULT_LARGER_PCT),
        more_memory: args["max_more_memory"]
            .as_f64()
            .unwrap_or(DEFAULT_MORE_MEMORY_PCT),
        slower: args["max_slower"].as_f64(),
    };
    let report = old.check(now, &budget)?;
    Ok(json!({
        "within_budget": report.exceeded.is_empty(),
        "summary": report.summary(),
        "report": report
    }))
}

fn compare_two_programs(args: &Value) -> Result<Value, String> {
    require_unsandboxed(args)?;
    let path = |key: &str| PathBuf::from(args[key].as_str().unwrap_or_default());
    let bytes = args["byte_tolerance"].as_u64().map(u8::try_from);
    let average = args["picture_average"].as_f64();
    let pictures = args["picture_max"]
        .as_f64()
        .map(|largest| PictureLimits { largest, average });
    if average.is_some() && pictures.is_none() {
        return Err("picture_average needs picture_max".into());
    }
    let report = compare_programs(
        &ProgramConfig {
            before: path("before_path"),
            after: path("after_path"),
            case: program_case(args),
            startup_args: texts(args, "startup_args"),
            tolerance: Tolerance {
                numbers: args["tolerance"].as_f64(),
                bytes: bytes
                    .transpose()
                    .map_err(|_| "byte_tolerance goes up to 255")?,
                pictures,
            },
            rounds: count(args, "rounds", defaults::PROGRAM_ROUNDS),
            weights: score_weights(args)?,
        },
        |_| {},
    )?;
    Ok(json!({
        "accepted": report.accepted().is_ok(),
        "summary": report.summary(),
        "report": report
    }))
}

#[cfg(feature = "js")]
fn compare_javascript(args: &Value) -> Result<Value, String> {
    let text = |key: &str| {
        args.get(key)
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .ok_or_else(|| format!("missing {key}"))
    };
    let number = |key: &str, default: u64| args.get(key).and_then(Value::as_u64).unwrap_or(default);
    let candidates: Vec<PathBuf> = args
        .get("candidate_paths")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default();
    if candidates.is_empty() {
        return Err("missing candidate_paths".into());
    }
    let report = koval_lang_js::run(&koval_lang_js::JsConfig {
        original: text("original_path")?,
        candidates,
        cases: text("cases_path")?,
        rounds: number("rounds", defaults::JS_ROUNDS as u64) as usize,
        timeout_ms: number("timeout_ms", defaults::JS_TIMEOUT_MS),
        seed: number("seed", 1),
    })?;
    let markdown = report.to_markdown();
    Ok(json!({ "report": report, "markdown": markdown }))
}

#[cfg(not(feature = "js"))]
fn compare_javascript(_: &Value) -> Result<Value, String> {
    Err("this build has no `js` module (cargo feature `js`)".into())
}

fn count(args: &Value, key: &str, default: usize) -> usize {
    args[key].as_u64().map_or(default, |v| v as usize)
}

fn timeout_ms(args: &Value) -> u64 {
    args["timeout_ms"].as_u64().unwrap_or(defaults::TIMEOUT_MS)
}

fn score_weights(args: &Value) -> Result<ScoreWeights, String> {
    Request {
        goal: Goal::parse(args["goal"].as_str().unwrap_or("balanced"))?,
        max_slower: args["max_slower"].as_f64(),
        max_more_memory: args["max_more_memory"].as_f64(),
        max_larger: args["max_larger"].as_f64(),
        min_gain: args["min_gain"].as_f64(),
    }
    .weights()
}

/// The options of [`score_weights`], the same in every tool that names a winner.
fn add_goal_options(tools: &mut Value) {
    let percent = |text: &str| json!({ "type": "number", "minimum": 0, "description": text });
    let options = json!({
        "goal": { "type": "string", "enum": Goal::NAMES, "default": "balanced", "description": "What to improve. With speed, memory or size, the other two may get at most 10% worse unless a limit says otherwise." },
        "max_slower": percent("Most time a winner may add, in percent."),
        "max_more_memory": percent("Most memory a winner may add, in percent."),
        "max_larger": percent("Most size a winner may add, in percent."),
        "min_gain": percent("Least reduction of the goal a winner needs, in percent.")
    });
    for tool in tools.as_array_mut().into_iter().flatten() {
        let named = tool["name"].as_str().unwrap_or_default();
        if [
            "koval_compare_programs",
            "koval_evaluate_candidate",
            "koval_run_evolve",
            "koval_run_arena",
            "koval_gate25_sweep",
        ]
        .contains(&named)
            && let (Some(properties), Some(options)) = (
                tool["inputSchema"]["properties"].as_object_mut(),
                options.as_object(),
            )
        {
            properties.extend(options.clone());
        }
    }
}

fn corpus_config(args: &Value) -> CorpusConfig {
    CorpusConfig {
        custom_corpus_dir: args["corpus_dir"].as_str().map(PathBuf::from),
        profile: match args["corpus_profile"].as_str() {
            Some("security") => CorpusProfile::Security,
            Some("stress") => CorpusProfile::Stress,
            _ => CorpusProfile::Standard,
        },
        ..Default::default()
    }
}

fn dispatch_tool(
    name: &str,
    args: &Value,
    default_db: &Path,
    state: &mut McpServerState,
) -> Result<Value, String> {
    let allow_unsandboxed = args
        .get("allow_unsandboxed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let resolve_db = |a: &Value| -> PathBuf {
        a.get("db_path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| default_db.to_path_buf())
    };

    Ok(match name {
        "koval_doctor" => serde_json::to_value(state.toolchain()).map_err(|e| e.to_string())?,
        "koval_modules" => list_modules(&state.toolchain()),
        "koval_setup" => setup(args, state)?,
        "koval_compare_programs" => compare_two_programs(args)?,
        "koval_budget" => program_budget(args)?,
        "koval_hotspots" => {
            require_unsandboxed(args)?;
            let program = PathBuf::from(args["program_path"].as_str().unwrap_or_default());
            let report = find_hotspots(
                &program,
                &program_case(args),
                count(args, "top", 10),
                args["valgrind_timeout_ms"]
                    .as_u64()
                    .unwrap_or(defaults::VALGRIND_TIMEOUT_MS),
                |_| {},
            )?;
            json!({ "summary": report.summary(), "report": report })
        }
        "koval_compare_javascript" => compare_javascript(args)?,
        "koval_query_memory" => {
            let db = resolve_db(args);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
            if matches!(db.try_exists(), Ok(false)) {
                return Ok(json!({
                    "db_path": db, "verified_rules": [], "dead_ends": [],
                    "note": "This memory does not exist yet. The first run creates it."
                }));
            }
            let mem = EvolutionaryMemory::open_read_only(&db).map_err(|e| e.to_string())?;
            let rules = mem.top_rules(limit).map_err(|e| e.to_string())?;
            let dead_ends = mem.recent_dead_ends(limit).map_err(|e| e.to_string())?;
            json!({ "db_path": db, "verified_rules": rules, "dead_ends": dead_ends })
        }
        "koval_record_rule" => {
            let db = resolve_db(args);
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("mcp");
            let from_lang = args
                .get("from_lang")
                .and_then(Value::as_str)
                .unwrap_or("rust");
            let to_lang = args
                .get("to_lang")
                .and_then(Value::as_str)
                .unwrap_or("rust");
            let strategy = args
                .get("strategy")
                .and_then(Value::as_str)
                .unwrap_or("manual");
            let hypothesis = args.get("hypothesis").and_then(Value::as_str).unwrap_or("");
            let score_delta = args
                .get("score_delta")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let lat_pct = args
                .get("latency_delta_pct")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let rss_pct = args
                .get("rss_delta_pct")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);

            EvolutionaryMemory::open(&db)
                .and_then(|m| {
                    m.record_hint(
                        target_name,
                        from_lang,
                        to_lang,
                        strategy,
                        hypothesis,
                        score_delta,
                        lat_pct,
                        rss_pct,
                    )
                })
                .map_err(|e| e.to_string())?;
            json!({ "ok": true, "status": "hint", "db_path": db })
        }
        "koval_run_evolve" => {
            let Some(target_path) = args.get("target_path").and_then(Value::as_str) else {
                return Err("missing target_path".into());
            };
            let target = PathBuf::from(target_path);
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("mcp_evolve")
                .to_string();
            let generations = args["generations"]
                .as_u64()
                .map_or(defaults::GENERATIONS, |v| v as u32);
            let candidates_file = args
                .get("candidates_file")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            // A file never calls the model. An explicit dry run selects built-in examples.
            let dry_run = args
                .get("dry_run")
                .and_then(Value::as_bool)
                .unwrap_or(candidates_file.is_none());
            let db = resolve_db(args);
            let seq = MCP_CALL_SEQ.fetch_add(1, Ordering::Relaxed);

            let bench_scale = args
                .get("bench_scale")
                .and_then(Value::as_u64)
                .unwrap_or(defaults::BENCH_SCALE as u64)
                .max(1) as usize;
            let max_repair_attempts =
                count(args, "max_repairs", defaults::MAX_REPAIRS as usize) as u32;
            let gc_keep_window =
                count(args, "gc_keep_window", defaults::KEEP_GENERATIONS as usize) as u32;

            let explore_languages: Vec<Language> = args
                .get("explore_languages")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .filter_map(Language::from_str_opt)
                        .collect()
                })
                .unwrap_or_default();

            let cfg = LoopConfig {
                target_name,
                baseline_language: Language::from_path(&target),
                baseline_source: target,
                explore_languages,
                workspace_dir: PathBuf::from(format!(
                    ".koval_mcp_tmp/evolve_{}_{}",
                    std::process::id(),
                    seq
                )),
                memory_db: db,
                generations,
                beam_width: count(args, "beam_width", defaults::BEAM_WIDTH),
                max_repair_attempts,
                convergence_min_delta: 1.5,
                warmup_runs: 1,
                bench_runs: count(args, "bench_runs", defaults::BENCH_RUNS),
                bench_scale,
                persistent: args
                    .get("persistent")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                security_profile: match args
                    .get("security_profile")
                    .and_then(Value::as_str)
                    .unwrap_or("strict")
                {
                    "relaxed" => koval_core::contract::SecurityProfile::Relaxed,
                    _ => koval_core::contract::SecurityProfile::Strict,
                },
                output_language: crate::loop_engine::OutputLanguage::from_str_opt(
                    args.get("output_lang")
                        .and_then(Value::as_str)
                        .unwrap_or("auto"),
                )
                .unwrap_or(crate::loop_engine::OutputLanguage::Auto),
                gc_keep_window,
                timeout_ms: timeout_ms(args),
                corpus: corpus_config(args),
                weights: score_weights(args)?,
            };
            let ai_cfg = AiConfig::from_env(dry_run, candidates_file);
            let outcome = run_evolution_with_policy(
                &cfg,
                &ai_cfg,
                Default::default(),
                |_| {},
                allow_unsandboxed,
            )?;
            let mut result = serde_json::to_value(outcome).map_err(|e| e.to_string())?;
            result["dry_run"] = dry_run.into();
            result
        }
        "koval_run_arena" => {
            let Some(target_path) = args.get("target_path").and_then(Value::as_str) else {
                return Err("missing target_path".into());
            };
            let target = PathBuf::from(target_path);
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("mcp_arena")
                .to_string();
            let languages: Vec<Language> = args
                .get("languages")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .filter_map(Language::from_str_opt)
                        .collect()
                })
                .filter(|v: &Vec<Language>| !v.is_empty())
                .unwrap_or_else(|| {
                    vec![Language::Rust, Language::Blood, Language::Zig, Language::C]
                });
            let sec_profile = match args
                .get("security_profile")
                .and_then(Value::as_str)
                .unwrap_or("strict")
            {
                "relaxed" => koval_core::contract::SecurityProfile::Relaxed,
                _ => koval_core::contract::SecurityProfile::Strict,
            };
            let bench_runs = count(args, "bench_runs", defaults::BENCH_RUNS).max(1);
            let bench_scale = args
                .get("bench_scale")
                .and_then(Value::as_u64)
                .unwrap_or(defaults::BENCH_SCALE as u64)
                .max(1) as usize;
            let candidates_file = args
                .get("candidates_file")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            // A file never calls the model. An explicit dry run selects built-in examples.
            let dry_run = args
                .get("dry_run")
                .and_then(Value::as_bool)
                .unwrap_or(candidates_file.is_none());
            let seq = MCP_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
            let arena_cfg = ArenaConfig {
                target_name,
                baseline_language: Language::from_path(&target),
                baseline_source: target,
                languages,
                workspace_dir: PathBuf::from(format!(
                    ".koval_mcp_tmp/arena_{}_{}",
                    std::process::id(),
                    seq
                )),
                security_profile: sec_profile,
                max_repair_attempts: count(args, "max_repairs", defaults::MAX_REPAIRS as usize)
                    as u32,
                warmup_runs: 1,
                bench_runs,
                bench_scale,
                timeout_ms: timeout_ms(args),
                corpus: corpus_config(args),
                weights: score_weights(args)?,
            };
            let ai_cfg = AiConfig::from_env(dry_run, candidates_file);
            let report = run_arena_with_policy(&arena_cfg, &ai_cfg, &[], allow_unsandboxed)?;
            let markdown = report.to_markdown();
            json!({ "report": report, "markdown": markdown, "dry_run": dry_run })
        }
        "koval_clean_workspace" => {
            let workdir = args
                .get("workdir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(".koval_mcp_tmp"));
            let keep_shared_cache = args
                .get("keep_shared_cache")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let rep = clean_workspace(&workdir, keep_shared_cache);
            // The builds it points to may be gone, also after a partial clean.
            state.oracle_cache.clear();
            if let Some(warning) = rep.warning {
                return Err(warning);
            }
            serde_json::to_value(rep).map_err(|e| e.to_string())?
        }
        "koval_ingest_reviews" => {
            let db = resolve_db(args);
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("global");
            let anonymize = args
                .get("anonymize")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let res = if let Some(raw_json) = args.get("reviews_json").and_then(Value::as_str) {
                crate::review_ingest::ingest_reviews_json(raw_json, &db, target_name, anonymize)
            } else if let Some(file_path) = args.get("file_path").and_then(Value::as_str) {
                crate::review_ingest::ingest_reviews_file(
                    Path::new(file_path),
                    &db,
                    target_name,
                    anonymize,
                )
            } else if let (Some(repo), Some(pr)) = (
                args.get("repo").and_then(Value::as_str),
                args.get("pr_number").and_then(Value::as_u64),
            ) {
                crate::review_ingest::ingest_github_pr_reviews(
                    repo,
                    pr,
                    &db,
                    target_name,
                    anonymize,
                )
            } else {
                Err("provide `reviews_json`, `file_path`, or (`repo` + `pr_number`)".into())
            };
            serde_json::to_value(res?).map_err(|e| e.to_string())?
        }
        "koval_gate25_sweep" => {
            let Some(src_path) = args.get("source_path").and_then(Value::as_str) else {
                return Err("missing source_path".into());
            };
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("gate25_target")
                .to_string();
            let sec_profile = match args
                .get("security_profile")
                .and_then(Value::as_str)
                .unwrap_or("strict")
            {
                "relaxed" => koval_core::contract::SecurityProfile::Relaxed,
                _ => koval_core::contract::SecurityProfile::Strict,
            };
            let bench_runs = count(args, "bench_runs", defaults::BENCH_RUNS);
            let bench_scale = args
                .get("bench_scale")
                .and_then(Value::as_u64)
                .unwrap_or(defaults::BENCH_SCALE as u64)
                .max(1) as usize;
            let enable_pgo = args
                .get("enable_pgo")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let seq = MCP_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
            let cfg = koval_core::gate25::Gate25Config {
                target_name,
                source_path: PathBuf::from(src_path),
                workspace_dir: PathBuf::from(format!(
                    ".koval_mcp_tmp/g25_{}_{}",
                    std::process::id(),
                    seq
                )),
                security_profile: sec_profile,
                corpus: corpus_config(args),
                warmup_runs: 1,
                bench_runs: bench_runs.max(1),
                bench_scale,
                timeout_ms: timeout_ms(args),
                weights: score_weights(args)?,
                enable_pgo,
            };
            let report = koval_core::gate25::run_gate25_sweep(&cfg)?;
            let markdown = report.to_markdown();
            json!({ "report": report, "markdown": markdown })
        }
        "koval_evaluate_candidate" => {
            let Some(base_path) = args.get("baseline_path").and_then(Value::as_str) else {
                return Err("missing baseline_path".into());
            };
            let Some(code) = args.get("candidate_code").and_then(Value::as_str) else {
                return Err("missing candidate_code".into());
            };
            let tc = state.toolchain();
            let lang = args
                .get("language")
                .and_then(Value::as_str)
                .and_then(Language::from_str_opt)
                .unwrap_or(Language::Rust);
            let backend = args
                .get("backend")
                .and_then(Value::as_str)
                .and_then(Backend::from_str_opt)
                .filter(|b| b.is_compatible_with(lang))
                .ok_or("backend incompatible with language")?;
            let target_name = args
                .get("target_name")
                .and_then(Value::as_str)
                .unwrap_or("mcp_kernel");
            let strategy = args
                .get("strategy")
                .and_then(Value::as_str)
                .unwrap_or("mcp_candidate");
            let hypothesis = args
                .get("hypothesis")
                .and_then(Value::as_str)
                .unwrap_or("Agent-proposed optimization via MCP");
            let allow_unsafe = matches!(
                args.get("security_profile").and_then(Value::as_str),
                Some("relaxed")
            );
            let bench_scale = args
                .get("bench_scale")
                .and_then(Value::as_u64)
                .unwrap_or(defaults::BENCH_SCALE as u64)
                .max(1) as usize;
            let record_memory = args
                .get("record_memory")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let db = resolve_db(args);

            // Mandatory contract & security validation BEFORE compiling untrusted MCP code
            let proposal = CandidateProposal {
                id: "P1".into(),
                language: lang,
                backend,
                strategy: strategy.to_string(),
                hypothesis: hypothesis.to_string(),
                invariants: vec!["bit-exact ABI".into()],
                source_code: code.to_string(),
            };
            if let Err(err) = validate_candidate(&proposal, allow_unsafe) {
                return Ok(json!({
                    "error": format!("candidate rejected by contract validator: {err}"),
                    "contract_violation": true
                }));
            }

            if !allow_unsafe {
                koval_core::sandbox::sandbox_status().require_for_candidate(
                    koval_core::contract::SecurityProfile::Strict,
                    allow_unsandboxed,
                )?;
            }
            let base_src = std::fs::read_to_string(base_path)
                .map_err(|e| format!("read baseline failed: {e}"))?;
            let ws = PathBuf::from(".koval_mcp_tmp");
            // Two evaluations at once would also spoil each other's times.
            let _lock = koval_core::compiler::wait_for_workspace(&ws)?;
            let base_hash = sha256_hex(base_src.as_bytes());
            let weights = score_weights(args)?;
            let corpus_cfg = corpus_config(args);
            let bench_runs = count(args, "bench_runs", defaults::BENCH_RUNS);
            let timeout_ms = timeout_ms(args);
            let base_lang = Language::from_path(Path::new(base_path));
            let base_backend = adapter_for(base_lang).default_backend(&tc);
            let custom_examples = corpus_cfg.custom_corpus_dir.is_some();
            let mode = if allow_unsafe { "relaxed" } else { "strict" };
            let cache_key = format!(
                "{base_path}\n{base_hash} {mode} {base_backend:?} {bench_runs}x{bench_scale} {timeout_ms} {:?} {custom_examples}",
                corpus_cfg.profile
            );
            // A directory can change between calls, even at the same path.
            let oracle_cached = if !custom_examples
                && state
                    .oracle_cache
                    .get(&cache_key)
                    .is_some_and(|cached| cached.oracle.binary_path.is_file())
            {
                state.cache_hits += 1;
                true
            } else {
                let corpus = Corpus::for_search(&corpus_cfg)?;
                let base_dir = ws.join(format!(
                    "baseline_{}_{}_{mode}",
                    std::process::id(),
                    &base_hash[..12]
                ));
                let base_art = compile_candidate_with_toolchain(
                    &base_dir,
                    "mcp_baseline",
                    base_lang,
                    base_backend,
                    &base_src,
                    &tc,
                    allow_unsafe,
                )
                .map_err(|e| format!("baseline compile failed: {e}"))?;

                let oracle = BaselineOracle::establish_with_scale(
                    &base_art.binary_path,
                    Some(&base_art.work_dir),
                    base_lang,
                    base_art.binary_bytes,
                    &corpus,
                    1,
                    bench_runs,
                    timeout_ms,
                    bench_scale,
                )
                .map_err(|e| format!("oracle failed: {e}"))?;
                state.oracle_cache.insert(
                    cache_key.clone(),
                    CachedOracle {
                        base_lang,
                        corpus,
                        oracle,
                    },
                );
                false
            };

            let Some(cached) = state.oracle_cache.get(&cache_key) else {
                return Err("internal oracle cache error".into());
            };

            let mem_opt = if record_memory {
                Some(EvolutionaryMemory::open(&db).map_err(|e| e.to_string())?)
            } else {
                None
            };

            let call_seq = MCP_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand_dir = ws.join(format!("cand_{}_{}", std::process::id(), call_seq));
            let cand_crate = format!("mcp_cand_{call_seq}");
            let cand_art = match compile_candidate_with_toolchain(
                &cand_dir,
                &cand_crate,
                lang,
                backend,
                code,
                &tc,
                allow_unsafe,
            ) {
                Ok(a) => a,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&cand_dir);
                    let msg = format!("candidate compile failed: {e}");
                    if !matches!(e, koval_core::compiler::CompileError::BuildFailed { .. }) {
                        return Err(msg);
                    }
                    if let Some(mem) = &mem_opt {
                        mem.record_dead_end(target_name, lang.as_str(), strategy, &msg, None)
                            .map_err(|e| e.to_string())?;
                    }
                    return Ok(json!({ "error": msg, "persisted_to_memory": mem_opt.is_some() }));
                }
            };

            let gate1 = cached.oracle.verify_gate1_with_policy(
                cand_art.gate1_binary(),
                &cached.corpus,
                lang,
                !allow_unsafe,
            );
            let mut report = cached.oracle.benchmark_gate2_with_quality(
                &cand_art.binary_path,
                Some(&cand_art.work_dir),
                lang,
                cand_art.binary_bytes,
                &cached.corpus,
                1,
                bench_runs,
                &weights,
                gate1,
                cand_art.budget_warnings.clone(),
                cand_art.warning_count,
            );
            // The original may have been timed hours ago. The duel times both again in turns, on
            // inputs the caller has not seen.
            let settled = if report.gate1.passed {
                DuelGround::prepare_scaled(
                    &cached.oracle.binary_path,
                    base_lang,
                    &corpus_cfg,
                    bench_runs,
                    timeout_ms,
                    bench_scale,
                )
                .map(|ground| {
                    ground.settle_with_details(
                        &mut report,
                        cand_art.gate1_binary(),
                        &cand_art.binary_path,
                        lang,
                        !allow_unsafe,
                        &cached.oracle.baseline_telemetry,
                        &weights,
                    )
                })
            } else {
                Ok(None)
            };
            let _ = std::fs::remove_dir_all(&cand_dir);
            let (duel, duel_details) = settled?.unzip();

            let mut persisted = false;
            if let Some(mem) = &mem_opt {
                let run_id = mem
                    .start_run(
                        target_name,
                        &cached.oracle.expected_sha256,
                        cached.oracle.baseline_telemetry.median_ms,
                        cached.oracle.baseline_telemetry.hw.peak_rss_kb,
                        cached.oracle.baseline_telemetry.binary_bytes,
                    )
                    .map_err(|e| e.to_string())?;
                mem.record_candidate(
                    run_id,
                    1,
                    "MCP",
                    lang.as_str(),
                    backend.as_str(),
                    strategy,
                    report.gate1.passed,
                    report.score_delta,
                    report.telemetry.as_ref().map(|t| t.median_ms),
                    report.telemetry.as_ref().map(|t| t.hw.peak_rss_kb),
                    report.telemetry.as_ref().map(|t| t.binary_bytes),
                    code,
                )
                .map_err(|e| e.to_string())?;
                if !report.gate1.passed {
                    mem.record_gate_failure(target_name, lang.as_str(), strategy, &report.gate1)
                        .map_err(|e| e.to_string())?;
                } else if report.score_delta > 0.0
                    && let Some(tel) = &report.telemetry
                {
                    let lat_pct = if cached.oracle.baseline_telemetry.median_ms > 0.0 {
                        (cached.oracle.baseline_telemetry.median_ms - tel.median_ms)
                            / cached.oracle.baseline_telemetry.median_ms
                            * 100.0
                    } else {
                        0.0
                    };
                    let rss_pct = if cached.oracle.baseline_telemetry.hw.peak_rss_kb > 0
                        && tel.hw.peak_rss_kb > 0
                    {
                        (cached.oracle.baseline_telemetry.hw.peak_rss_kb as f64
                            - tel.hw.peak_rss_kb as f64)
                            / cached.oracle.baseline_telemetry.hw.peak_rss_kb as f64
                            * 100.0
                    } else {
                        0.0
                    };
                    mem.record_hint(
                        target_name,
                        cached.base_lang.as_str(),
                        lang.as_str(),
                        strategy,
                        hypothesis,
                        report.score_delta,
                        lat_pct,
                        rss_pct,
                    )
                    .map_err(|e| e.to_string())?;
                }
                persisted = true;
            }

            json!({
                "compiler_used": cand_art.compiler_used,
                "safety_guarantee": cand_art.safety_guarantee,
                "compile_ms": cand_art.compile_ms,
                "baseline_sha256": cached.oracle.expected_sha256,
                "baseline_source_sha256": base_hash,
                "duel": duel,
                "duel_details": duel_details,
                "baseline_ms": cached.oracle.baseline_telemetry.median_ms,
                "oracle_cached": oracle_cached,
                "custom_examples": cached.corpus.custom_count,
                "persisted_to_memory": persisted,
                "report": report
            })
        }
        _ => return Err(format!("unknown tool: {name}")),
    })
}
