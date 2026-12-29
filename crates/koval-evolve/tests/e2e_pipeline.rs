#![forbid(unsafe_code)]

use koval_core::compiler::compile_candidate;
use koval_core::contract::validate_repair_identity;
use koval_core::contract::{Backend, Language, extract_json_object, parse_and_validate_batch};
use koval_core::corpus::{Corpus, CorpusConfig, encode_frames};
use koval_core::oracle::{BaselineOracle, ScoreWeights, run_binary_once};
use koval_core::profiler::collect_hardware_profile;
use koval_evolve::ai_client::AiConfig;
use koval_evolve::loop_engine::{LoopConfig, ProgressEvent, run_evolution_loop_with_progress};
use koval_evolve::mcp::{McpServerState, handle_jsonrpc_line};
use koval_evolve::memory::EvolutionaryMemory;
use serde_json::json;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn mcp_clean_skips_an_unmarked_directory() {
    let tmp = koval_core::sandbox::PrivateDir::new("mcp_clean").unwrap();
    let user_dir = tmp.path().join("candidate");
    std::fs::create_dir(&user_dir).unwrap();
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "koval_clean_workspace", "arguments": {"workdir": tmp.path()}}});
    let response = handle_jsonrpc_line(
        &request.to_string(),
        Path::new("unused"),
        &mut McpServerState::default(),
    )
    .unwrap();
    assert!(
        response["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Nothing removed")
    );
    assert!(user_dir.exists());
}

#[test]
fn mcp_distinguishes_rpc_errors_from_failed_tools() {
    let tmp = koval_core::sandbox::PrivateDir::new("mcp_errors").unwrap();
    let db = tmp.path().join("broken.db");
    std::fs::write(&db, b"invalid database").unwrap();
    let mut state = McpServerState::default();
    let absent = tmp.path().join("absent.db");
    let query = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "koval_query_memory"}});
    let reply = handle_jsonrpc_line(&query.to_string(), &absent, &mut state).unwrap();
    assert_eq!(reply["result"]["isError"], false);
    assert!(!absent.exists(), "reading must not create a memory");
    let mut call = |params: serde_json::Value| {
        let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params});
        handle_jsonrpc_line(&req.to_string(), &db, &mut state).unwrap()
    };
    for params in [
        json!({}),
        json!({"name": "unknown"}),
        json!({"name": "koval_doctor", "arguments": []}),
    ] {
        let reply = call(params);
        assert_eq!(reply["error"]["code"], -32602);
        assert!(reply.get("result").is_none());
    }
    for params in [
        json!({"name": "koval_query_memory"}),
        json!({"name": "koval_ingest_reviews", "arguments": {"file_path": tmp.path().join("missing")}}),
        json!({"name": "koval_run_arena", "arguments": {"target_path": "unused", "dry_run": 1}}),
    ] {
        let reply = call(params);
        assert_eq!(reply["result"]["isError"], true);
        assert!(
            reply["result"]["content"][0]["text"]
                .as_str()
                .is_some_and(|t| !t.is_empty())
        );
        assert!(reply.get("error").is_none());
    }
}

#[test]
fn mcp_tool_annotations_describe_side_effects() {
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
    let reply = handle_jsonrpc_line(
        &req.to_string(),
        Path::new("unused"),
        &mut McpServerState::default(),
    )
    .unwrap();
    for tool in reply["result"]["tools"].as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        let hints = &tool["annotations"];
        let read = matches!(
            name,
            "koval_modules" | "koval_doctor" | "koval_query_memory" | "koval_compare_javascript"
        );
        let clean = name == "koval_clean_workspace";
        assert_eq!(hints["readOnlyHint"], read);
        // Saving a mark replaces the one before.
        let replaces = name == "koval_budget";
        assert_eq!(hints["destructiveHint"], clean || replaces);
        assert_eq!(hints["idempotentHint"], read || clean);
        assert_eq!(
            hints["openWorldHint"],
            matches!(
                name,
                "koval_run_evolve"
                    | "koval_run_arena"
                    | "koval_setup"
                    | "koval_ingest_reviews"
                    | "koval_compare_programs"
                    | "koval_budget"
                    | "koval_hotspots"
            )
        );
    }
}

#[test]
fn mcp_measurements_report_isolation_even_on_error() {
    let mut state = McpServerState::default();
    for name in [
        "koval_evaluate_candidate",
        "koval_run_evolve",
        "koval_run_arena",
        "koval_gate25_sweep",
        "koval_compare_javascript",
    ] {
        let request =
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name}});
        let response =
            handle_jsonrpc_line(&request.to_string(), Path::new("unused"), &mut state).unwrap();
        assert_eq!(response["result"]["isError"], true);
        let result: serde_json::Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(
            result["sandbox"],
            koval_core::sandbox::sandbox_status().label
        );
        assert!(result.get("sandbox_warning").is_some());
    }
}

#[test]
fn e2e_dry_run_evolution_and_shrinker_rejection() {
    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    assert!(
        baseline.exists(),
        "baseline kernel missing at {}",
        baseline.display()
    );

    let tmp = std::env::temp_dir().join(format!("koval_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tmp");

    let db_path = tmp.join("e2e_memory.db");
    let cfg = LoopConfig {
        target_name: "e2e_kv_kernel".into(),
        baseline_source: baseline.clone(),
        baseline_language: Language::Rust,
        explore_languages: Vec::new(),
        workspace_dir: tmp.join("ws"),
        memory_db: db_path.clone(),
        generations: 1,
        beam_width: 2,
        max_repair_attempts: 1,
        convergence_min_delta: 1.0,
        warmup_runs: 1,
        bench_runs: 2,
        bench_scale: 2,
        persistent: false,
        security_profile: koval_evolve::loop_engine::SecurityProfile::Strict,
        output_language: koval_evolve::loop_engine::OutputLanguage::Auto,
        gc_keep_window: 2,
        timeout_ms: 15_000,
        corpus: CorpusConfig {
            seed: 42,
            property_cases: 16,
            fuzz_cases: 24,
            max_payload_bytes: 512,
            custom_corpus_dir: None,
            profile: Default::default(),
        },
        weights: ScoreWeights::default(),
    };
    let ai_cfg = AiConfig::from_env(true, None);

    let mut saw_baseline_event = false;
    let mut evaluated_events = 0usize;
    let outcome = run_evolution_loop_with_progress(&cfg, &ai_cfg, |ev| match ev {
        ProgressEvent::BaselineEstablished { .. } => saw_baseline_event = true,
        ProgressEvent::CandidateEvaluated { .. } => evaluated_events += 1,
        _ => {}
    })
    .expect("e2e evolution should succeed");

    assert!(saw_baseline_event);
    assert_eq!(evaluated_events, 2);
    assert_eq!(outcome.generations.len(), 1);
    for c in &outcome.generations[0].candidates {
        assert!(
            c.report.gate1.passed,
            "dry-run candidate {} must be bit-exact: {:?}",
            c.proposal.id, c.report.gate1.failure_reason
        );
    }

    let mem = EvolutionaryMemory::open(&db_path).expect("open e2e db");
    assert_eq!(mem.count_candidates().expect("count"), 2);

    // Now verify Gate 1 rejects a deliberately corrupted candidate and shrinks a counterexample!
    let base_code = std::fs::read_to_string(&baseline).expect("read baseline");
    let corpus = Corpus::generate(&cfg.corpus).unwrap();
    let base_art = compile_candidate(
        &tmp.join("shrink_base"),
        "e2e_shrink_base",
        Language::Rust,
        Backend::Forge,
        &base_code,
        false,
    )
    .expect("compile base");

    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        1,
        15_000,
    )
    .expect("oracle");

    let buggy_code = r#"#![forbid(unsafe_code)]
use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut len_buf = [0u8; 4];
    loop {
        match stdin.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        let mut frame = vec![0u8; len];
        stdin.read_exact(&mut frame)?;
        let out = [0u8; 24]; // deliberately wrong constant output
        stdout.write_all(&24u32.to_le_bytes())?;
        stdout.write_all(&out)?;
    }
    stdout.flush()
}
"#;

    let buggy_art = compile_candidate(
        &tmp.join("shrink_buggy"),
        "e2e_shrink_buggy",
        Language::Rust,
        Backend::Forge,
        buggy_code,
        false,
    )
    .expect("compile buggy");

    let report = oracle.evaluate_candidate(
        &buggy_art.binary_path,
        Some(&buggy_art.work_dir),
        Language::Rust,
        buggy_art.binary_bytes,
        &corpus,
        0,
        1,
        &ScoreWeights::default(),
        Vec::new(),
    );
    assert!(!report.gate1.passed);
    assert!(report.gate1.shrunk_counterexample_hex.is_some());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn compiles_candidate_inside_parent_workspace_and_forbids_unsafe() {
    // Compiling inside a subdirectory of the parent Cargo workspace must NOT collide
    let ws = repo_root().join(format!(".koval_ws_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);

    let safe_src = r#"fn main() { println!("ok"); }"#;
    let art = compile_candidate(
        &ws.join("cand_safe"),
        "ws_safe_cand",
        Language::Rust,
        Backend::Llvm,
        safe_src,
        false,
    )
    .expect("candidate inside parent workspace must compile cleanly");
    assert!(art.binary_path.exists());
    assert!(ws.join(".shared_target").exists());

    // Even without `#![forbid(unsafe_code)]` in source, compiler-level `-F unsafe-code` must reject unsafe
    let unsafe_src = r#"fn main() { let x = 1; let p: *const i32 = &x; let _ = unsafe { *p }; }"#;
    let res = compile_candidate(
        &ws.join("cand_unsafe"),
        "ws_unsafe_cand",
        Language::Rust,
        Backend::Llvm,
        unsafe_src,
        false,
    );
    assert!(
        res.is_err(),
        "compiler-level -F unsafe-code must reject unsafe block"
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn profiler_handles_over_1mb_payload_without_pipe_deadlock() {
    let tmp = std::env::temp_dir().join(format!("koval_prof_1mb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    // Echo kernel that outputs >1 MB back to stdout while reading >1 MB from stdin
    let echo_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut buf = [0u8; 65536];
    loop {
        let n = stdin.read(&mut buf)?;
        if n == 0 { break; }
        stdout.write_all(&buf[..n])?;
    }
    stdout.flush()
}
"#;
    let art = compile_candidate(
        &tmp.join("echo"),
        "rf_echo_1mb",
        Language::Rust,
        Backend::Llvm,
        echo_src,
        false,
    )
    .expect("compile echo");

    let big_payload = vec![b'A'; 1_200_000];
    let wire = encode_frames(&[big_payload]);
    assert!(wire.len() > 1_048_576);

    let prof = collect_hardware_profile(
        &art.binary_path,
        Some(&art.work_dir),
        Language::Rust,
        &wire,
        "",
        Vec::new(),
        10_000,
    );
    if Path::new("/usr/bin/time").exists() {
        assert!(
            prof.peak_rss_kb > 0,
            "expected non-zero RSS from /usr/bin/time"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn watchdog_kills_hung_binary_and_shrinker_handles_missing_frames() {
    let tmp = std::env::temp_dir().join(format!("koval_wd_shrink_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    // 1. Watchdog test: infinite loop binary killed cleanly
    let hang_src =
        r#"fn main() { loop { std::thread::sleep(std::time::Duration::from_secs(60)); } }"#;
    let hang_art = compile_candidate(
        &tmp.join("hang"),
        "rf_hang_test",
        Language::Rust,
        Backend::Llvm,
        hang_src,
        false,
    )
    .expect("compile hang");

    let t0 = std::time::Instant::now();
    let err = run_binary_once(&hang_art.binary_path, b"", 350)
        .err()
        .expect("hung binary must time out");
    assert!(err.contains("timeout exceeded"), "unexpected error: {err}");
    assert!(
        t0.elapsed().as_millis() < 5000,
        "watchdog took too long to kill hung process"
    );

    // 2. Shrinker missing-frames test: baseline echoes every frame, candidate drops after 1st frame
    let baseline_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut lb = [0u8; 4];
    loop {
        match stdin.read_exact(&mut lb) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        stdin.read_exact(&mut buf)?;
        stdout.write_all(&lb)?;
        stdout.write_all(&buf)?;
    }
    stdout.flush()
}
"#;
    let truncating_src = r#"use std::io::{self, Read, Write};
fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut lb = [0u8; 4];
    if stdin.read_exact(&mut lb).is_ok() {
        let len = u32::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        stdin.read_exact(&mut buf)?;
        stdout.write_all(&lb)?;
        stdout.write_all(&buf)?;
    }
    stdout.flush()
}
"#;

    let base_art = compile_candidate(
        &tmp.join("base"),
        "rf_trunc_base",
        Language::Rust,
        Backend::Llvm,
        baseline_src,
        false,
    )
    .expect("compile base");
    let trunc_art = compile_candidate(
        &tmp.join("trunc"),
        "rf_trunc_cand",
        Language::Rust,
        Backend::Llvm,
        truncating_src,
        false,
    )
    .expect("compile trunc");

    let corpus = Corpus::from_frames(
        1,
        vec![b"frame_one".to_vec(), b"frame_two_dropped".to_vec()],
    );
    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        1,
        10_000,
    )
    .expect("establish oracle");

    let g1 = oracle.verify_gate1(&trunc_art.binary_path, &corpus);
    assert!(!g1.passed, "truncating candidate must fail Gate 1");
    assert!(g1.shrunk_counterexample_hex.is_none());
    assert_eq!(
        g1.shrunk_counterexample_sequence_hex,
        Some(vec![String::new(), String::new()])
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_validates_security_ignores_notifications_and_caches_oracle() {
    let tmp = std::env::temp_dir().join(format!("koval_mcp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let db = tmp.join("mcp.db");
    let mut state = McpServerState::default();

    // 1. JSON-RPC 2.0 notification (no `id`) MUST return None
    let notif = json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}});
    assert!(handle_jsonrpc_line(&notif.to_string(), &db, &mut state).is_none());

    // 2. Security validation MUST reject forbidden ambient I/O before compiling
    let baseline = repo_root().join("examples/kernels/rust_baseline/src/main.rs");
    let bad_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "koval_evaluate_candidate",
            "arguments": {
                "baseline_path": baseline.to_string_lossy(),
                "candidate_code": "fn main() { let _ = std::process::Command::new(\"ls\"); }",
                "language": "rust",
                "backend": "llvm",
                "record_memory": false
            }
        }
    });
    let resp = handle_jsonrpc_line(&bad_req.to_string(), &db, &mut state).expect("response");
    assert_eq!(resp["result"]["isError"], false);
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("contract_violation"),
        "MCP must reject banned token before compiling: {text}"
    );

    // 3. Oracle caching across two valid evaluations of the same baseline
    let good_code = std::fs::read_to_string(&baseline).expect("read baseline");
    let good_req = |id: u64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "koval_evaluate_candidate",
                "arguments": {
                    "baseline_path": baseline.to_string_lossy(),
                    "candidate_code": good_code,
                    "allow_unsandboxed": true,
                    "language": "rust",
                    "backend": "llvm",
                    "record_memory": false
                }
            }
        })
    };

    let r1 = handle_jsonrpc_line(&good_req(2).to_string(), &db, &mut state).expect("r1");
    assert_eq!(r1["result"]["isError"], false);
    let t1 = r1["result"]["content"][0]["text"].as_str().unwrap_or("");
    let measured: serde_json::Value = serde_json::from_str(t1).unwrap();
    assert_eq!(
        measured["sandbox"],
        koval_core::sandbox::sandbox_status().label
    );
    assert!(
        t1.contains("\"oracle_cached\": false"),
        "first call populates cache: {t1}"
    );
    assert_eq!(state.cache_hits, 0);

    let r2 = handle_jsonrpc_line(&good_req(3).to_string(), &db, &mut state).expect("r2");
    let t2 = r2["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        t2.contains("\"oracle_cached\": true"),
        "second call must hit cache: {t2}"
    );
    assert_eq!(state.cache_hits, 1);
    let answer: serde_json::Value = serde_json::from_str(t2).unwrap();
    assert!(
        answer["duel"]["verdict"].is_string(),
        "a duel decides it: {t2}"
    );
    assert_eq!(answer["duel_details"]["decided_by"], "whole_process_time");

    let mut relaxed = good_req(4);
    relaxed["params"]["arguments"]["security_profile"] = "relaxed".into();
    let text = |reply: serde_json::Value| {
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    let r3 = text(handle_jsonrpc_line(&relaxed.to_string(), &db, &mut state).unwrap());
    assert!(
        r3.contains("\"oracle_cached\": false"),
        "another mode measures the original again: {r3}"
    );
    // One of every four examples waits for the duel, here too.
    let examples = tmp.join("examples");
    std::fs::create_dir_all(&examples).expect("mkdir");
    for i in 0..8 {
        std::fs::write(examples.join(i.to_string()), format!("example {i}")).expect("write");
    }
    let mut with_examples = good_req(7);
    with_examples["params"]["arguments"]["corpus_dir"] = json!(examples.to_string_lossy());
    let reply = text(handle_jsonrpc_line(&with_examples.to_string(), &db, &mut state).unwrap());
    let reply: serde_json::Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["custom_examples"], 6, "{reply}");
    let clean = json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "koval_clean_workspace"}});
    handle_jsonrpc_line(&clean.to_string(), &db, &mut state).unwrap();
    let r4 = text(handle_jsonrpc_line(&good_req(6).to_string(), &db, &mut state).unwrap());
    assert!(
        r4.contains("\"oracle_cached\": false") && r4.contains("\"passed\": true"),
        "cleaning forgets the deleted build: {r4}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(".koval_mcp_tmp");
}

#[test]
fn memory_deduplicates_rules_and_contract_extracts_fenced_json() {
    let mem = EvolutionaryMemory::open(Path::new(":memory:")).expect("mem");
    mem.record_verified_rule(
        "k",
        "rust",
        "rust",
        "zero_copy",
        "no alloc",
        10.0,
        20.0,
        15.0,
    )
    .expect("r1");
    mem.record_verified_rule(
        "k",
        "rust",
        "rust",
        "zero_copy",
        "no alloc",
        25.0,
        40.0,
        30.0,
    )
    .expect("r2");
    let rules = mem.top_rules(10).expect("top");
    assert_eq!(rules.len(), 1, "identical verified rules must deduplicate");
    assert!((rules[0].score_delta - 25.0).abs() < 0.01);

    let fenced = "Here is the JSON:\n```json\n{\"generation\":1,\"candidates\":[{\"id\":\"P1\",\"language\":\"rust\",\"backend\":\"llvm\",\"strategy\":\"clean\",\"hypothesis\":\"fast {braces} inside string\",\"invariants\":[\"exact\"],\"source_code\":\"fn main() { let _ = 1 + 2; }\"}]}\n```\nExtra trailing {noise}";
    let extracted = extract_json_object(fenced);
    let batch = parse_and_validate_batch(extracted, false).expect("valid fenced json");
    assert_eq!(batch.candidates.len(), 1);

    // Repair identity guard must reject Blood -> Rust silent drift
    let orig = batch.candidates[0].clone();
    let mut drifted = orig.clone();
    drifted.language = Language::Blood;
    drifted.backend = Backend::Blood;
    assert!(validate_repair_identity(&orig, &drifted).is_err());
}

fn call_mcp_tool(state: &mut McpServerState, name: &str, arguments: serde_json::Value) -> String {
    let req = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    let resp = handle_jsonrpc_line(&req.to_string(), Path::new(":memory:"), state).expect("call");
    resp["result"]["content"][0]["text"]
        .as_str()
        .expect("text")
        .to_string()
}

#[test]
fn manual_mcp_rules_never_become_verified() {
    let db = std::env::temp_dir().join(format!("rf_manual_{}.db", std::process::id()));
    let mut state = McpServerState::default();
    let reply = call_mcp_tool(
        &mut state,
        "koval_record_rule",
        json!({
            "target_name": "mcp", "from_lang": "rust", "to_lang": "rust",
            "db_path": db, "strategy": "manual", "hypothesis": "skip copies",
            "score_delta": 999, "status": "verified"
        }),
    );
    let result: serde_json::Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(result["status"], "hint");
    let reply = call_mcp_tool(&mut state, "koval_query_memory", json!({"db_path":db}));
    let memory: serde_json::Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(memory["verified_rules"], json!([]));
    std::fs::remove_file(db).unwrap();
}

#[test]
fn mcp_offers_what_the_console_offers_and_never_downloads_unseen() {
    let mut state = McpServerState::default();
    let modules = call_mcp_tool(&mut state, "koval_modules", json!({}));
    for tool in koval_core::installer::toolchains() {
        assert!(modules.contains(tool.name), "{} missing", tool.name);
    }

    let unknown = call_mcp_tool(&mut state, "koval_setup", json!({"languages": ["cobble"]}));
    assert!(unknown.contains("unknown language"), "{unknown}");
    let empty = call_mcp_tool(&mut state, "koval_setup", json!({"confirm": true}));
    assert!(empty.contains("missing languages"), "{empty}");
    // Confirming before having seen the plan only shows it.
    let first = call_mcp_tool(
        &mut state,
        "koval_setup",
        json!({"languages": ["zig"], "confirm": true}),
    );
    assert!(
        first.contains("\"downloaded\": false") || first.contains("only on Linux"),
        "{first}"
    );

    let js = call_mcp_tool(
        &mut state,
        "koval_compare_javascript",
        json!({"original_path": "a.mjs", "cases_path": "c.json"}),
    );
    assert!(
        js.contains("missing candidate_paths") || js.contains("no `js` module"),
        "{js}"
    );
}

#[test]
fn mcp_compares_programs_only_with_permission_and_checks_the_goal() {
    let mut state = McpServerState::default();
    // Any program that ends by itself will do, and this system surely has a compiler.
    let cargo = env!("CARGO");
    let mut args = json!({
        "before_path": cargo, "after_path": cargo, "args": ["--help"],
        "rounds": 1, "allow_unsandboxed": false
    });
    let refused = call_mcp_tool(&mut state, "koval_compare_programs", args.clone());
    assert!(refused.contains("ask the user"), "{refused}");
    args["allow_unsandboxed"] = true.into();
    args["goal"] = "size".into();
    args["min_gain"] = 50.into();
    let compared = call_mcp_tool(&mut state, "koval_compare_programs", args.clone());
    let compared: serde_json::Value = serde_json::from_str(&compared).expect("a report");
    assert_eq!(compared["report"]["identical"], true, "{compared}");
    assert_eq!(compared["accepted"], false, "{compared}");
    let mark = std::env::temp_dir().join(format!("koval_mark_{}.json", std::process::id()));
    let mut budget = json!({
        "program_path": cargo, "mark_path": mark, "args": ["--help"],
        "rounds": 1, "allow_unsandboxed": true, "save": true
    });
    let saved = call_mcp_tool(&mut state, "koval_budget", budget.clone());
    assert!(saved.contains("binary_bytes"), "{saved}");
    budget["save"] = false.into();
    budget["max_more_memory"] = 100.into();
    let checked = call_mcp_tool(&mut state, "koval_budget", budget);
    let _ = std::fs::remove_file(&mark);
    assert!(checked.contains("\"within_budget\": true"), "{checked}");
    args["goal"] = "sped".into();
    let refused = call_mcp_tool(&mut state, "koval_compare_programs", args);
    assert!(refused.contains("goal"), "{refused}");
}

#[test]
fn mcp_initialize_version_and_tools_list_advertise_v110_options() {
    let db = PathBuf::from(":memory:");
    let mut state = McpServerState::default();

    let init_req = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
    let init_resp = handle_jsonrpc_line(&init_req.to_string(), &db, &mut state).expect("init");
    assert_eq!(
        init_resp["result"]["serverInfo"]["version"].as_str(),
        Some(env!("CARGO_PKG_VERSION"))
    );

    let list_req = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}});
    let list_resp = handle_jsonrpc_line(&list_req.to_string(), &db, &mut state).expect("list");
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");

    let evolve_tool = tools
        .iter()
        .find(|t| t["name"] == "koval_run_evolve")
        .expect("koval_run_evolve present");
    let evolve_props = evolve_tool["inputSchema"]["properties"]
        .as_object()
        .expect("evolve properties");
    for key in [
        "persistent",
        "allow_unsandboxed",
        "security_profile",
        "output_lang",
        "corpus_profile",
        "gc_keep_window",
        "bench_scale",
        "max_repairs",
    ] {
        assert!(
            evolve_props.contains_key(key),
            "koval_run_evolve schema must advertise `{key}`"
        );
    }

    assert!(
        tools.iter().any(|t| t["name"] == "koval_clean_workspace"),
        "tools/list must advertise koval_clean_workspace"
    );

    let eval_tool = tools
        .iter()
        .find(|t| t["name"] == "koval_evaluate_candidate")
        .expect("koval_evaluate_candidate present");
    let eval_props = eval_tool["inputSchema"]["properties"]
        .as_object()
        .expect("eval properties");
    assert!(eval_props.contains_key("security_profile"));
    assert!(eval_props.contains_key("allow_unsandboxed"));
    assert!(eval_props.contains_key("bench_scale"));
    assert!(
        eval_props["backend"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("go"))
    );
}

#[test]
fn e2e_relaxed_security_profile_and_graceful_partial_cancellation() {
    use koval_evolve::loop_engine::{
        OutputLanguage, SecurityProfile, run_evolution_loop, run_evolution_loop_cancellable,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    let tmp = std::env::temp_dir().join(format!("koval_v110_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // Bit-exact candidate that uses a tiny `unsafe` block (must fail Strict, pass Relaxed)
    let unsafe_candidate_src = r##"use std::io::{self, BufReader, BufWriter, Read, Write};

fn parse_u64_strict(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() { return None; }
    let mut acc: u64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() { return None; }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

fn process_frame(frame: &[u8], out: &mut [u8; 24]) {
    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for part in frame.split(|&b| b == b';' || b == b'\n') {
        if part.is_empty() { continue; }
        if let Some(eq) = part.iter().position(|&b| b == b'=') {
            if eq > 0 {
                count += 1;
                let key = &part[..eq];
                for i in 0..key.len() {
                    let b = unsafe { *key.get_unchecked(i) };
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
                if let Some(v) = parse_u64_strict(&part[eq + 1..]) {
                    sum = sum.wrapping_add(v);
                }
            }
        }
    }
    out[0..8].copy_from_slice(&count.to_le_bytes());
    out[8..16].copy_from_slice(&sum.to_le_bytes());
    out[16..24].copy_from_slice(&hash.to_le_bytes());
}

fn main() -> io::Result<()> {
    let mut reader = BufReader::with_capacity(64 * 1024, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(64 * 1024, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut frame = Vec::with_capacity(4096);
    let mut out = [0u8; 24];
    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        frame.resize(len, 0);
        reader.read_exact(&mut frame)?;
        process_frame(&frame, &mut out);
        writer.write_all(&24u32.to_le_bytes())?;
        writer.write_all(&out)?;
    }
    writer.flush()
}
"##;

    let cand_json = json!({
        "generation": 1,
        "candidates": [{
            "id": "P1",
            "language": "rust",
            "backend": "llvm",
            "strategy": "unchecked_key_hash_relaxed",
            "hypothesis": "uses get_unchecked inside relaxed security profile while staying bit-exact",
            "invariants": ["bit-exact FNV1a + u64 overflow parity"],
            "source_code": unsafe_candidate_src
        }]
    });
    let cand_file = tmp.join("relaxed_cand.json");
    std::fs::write(&cand_file, cand_json.to_string()).expect("write cand json");

    let base_cfg = |profile: SecurityProfile, gens: u32, ws_name: &str| LoopConfig {
        target_name: "v110_relaxed_test".into(),
        baseline_source: baseline.clone(),
        baseline_language: Language::Rust,
        explore_languages: Vec::new(),
        workspace_dir: tmp.join(ws_name),
        memory_db: tmp.join("v110_mem.db"),
        generations: gens,
        beam_width: 1,
        max_repair_attempts: 0,
        convergence_min_delta: 0.0,
        warmup_runs: 0,
        bench_runs: 1,
        bench_scale: 1,
        persistent: false,
        security_profile: profile,
        output_language: OutputLanguage::Rust,
        gc_keep_window: 2,
        timeout_ms: 15_000,
        corpus: CorpusConfig {
            seed: 7,
            property_cases: 8,
            fuzz_cases: 8,
            max_payload_bytes: 256,
            custom_corpus_dir: None,
            profile: Default::default(),
        },
        weights: ScoreWeights::default(),
    };

    let ai_file = AiConfig::from_env(false, Some(cand_file));

    // Strict profile MUST reject the unsafe candidate
    let strict_res = koval_evolve::loop_engine::run_evolution_with_policy(
        &base_cfg(SecurityProfile::Strict, 1, "ws_strict"),
        &ai_file,
        Default::default(),
        |_| {},
        true,
    );
    assert!(
        strict_res.is_err(),
        "strict profile must reject unsafe candidate"
    );

    // Relaxed profile MUST accept, compile, and verify Gate 1 bit-exact!
    let relaxed_out = run_evolution_loop(
        &base_cfg(SecurityProfile::Relaxed, 1, "ws_relaxed"),
        &ai_file,
    )
    .expect("relaxed profile must compile and verify unsafe bit-exact candidate");
    assert_eq!(relaxed_out.generations.len(), 1);
    assert!(relaxed_out.generations[0].candidates[0].report.gate1.passed);

    // Graceful mid-run cancellation after Gen 1 MUST return Ok(partial outcome) instead of Err
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let flag_cb = Arc::clone(&cancel_flag);
    let ai_dry = AiConfig::from_env(true, None);
    let partial = run_evolution_loop_cancellable(
        &base_cfg(SecurityProfile::Strict, 3, "ws_cancel"),
        &ai_dry,
        cancel_flag,
        move |ev| {
            if matches!(ev, ProgressEvent::GenerationFinished { .. }) {
                flag_cb.store(true, Ordering::SeqCst);
            }
        },
    )
    .expect("cancelling after Gen 1 must return partial best champion cleanly");
    assert_eq!(
        partial.generations.len(),
        1,
        "loop must stop cleanly right after Gen 1 when cancelled"
    );
    assert_eq!(
        partial.status,
        koval_evolve::loop_engine::LoopStatus::Cancelled
    );
    assert!(partial.best_source_code.is_none(), "nothing was confirmed");
    assert!(partial.confirmation.is_none());
    assert!(partial.discarded_finalists.is_empty());
    assert!(partial.best_source_path.is_none());

    // OutputLanguage::Blood preservation across beam_width=1 truncation (when Blood v0.0.24 is installed)
    let tc = koval_core::compiler::ToolchainStatus::detect();
    if tc.blood_available {
        let blood_src =
            std::fs::read_to_string(root.join("examples/kernels/blood_candidate/src/main.blood"))
                .expect("read blood example");
        let mixed_json = json!({
            "generation": 1,
            "candidates": [
                {
                    "id": "P1",
                    "language": "rust",
                    "backend": "llvm",
                    "strategy": "fast_rust_competitor",
                    "hypothesis": "fast rust version",
                    "invariants": ["bit-exact"],
                    "source_code": unsafe_candidate_src.replace("unsafe { *key.get_unchecked(i) }", "key[i]")
                },
                {
                    "id": "P2",
                    "language": "blood",
                    "backend": "blood",
                    "strategy": "target_blood_output",
                    "hypothesis": "blood v0.0.24 bit-exact implementation",
                    "invariants": ["bit-exact"],
                    "source_code": blood_src
                }
            ]
        });
        let mixed_file = tmp.join("mixed_lang.json");
        std::fs::write(&mixed_file, mixed_json.to_string()).expect("write mixed");

        let mut cfg_blood = base_cfg(SecurityProfile::Strict, 1, "ws_out_blood");
        cfg_blood.beam_width = 1;
        cfg_blood.output_language = OutputLanguage::Blood;
        let out_blood = koval_evolve::loop_engine::run_evolution_with_policy(
            &cfg_blood,
            &AiConfig::from_env(false, Some(mixed_file)),
            Default::default(),
            |_| {},
            true,
        )
        .expect("output_lang=blood evolution should succeed");
        assert_eq!(
            out_blood.best_language,
            Language::Blood,
            "best_for_output_lang must preserve Blood champion even when beam_width=1"
        );
        assert!(
            out_blood
                .best_source_path
                .as_ref()
                .is_some_and(|p| p.exists()),
            "best_for_output_lang work_dir must be protected from cleanup"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn rattle_unproved_rejected_in_strict_and_allowed_in_relaxed() {
    use koval_core::contract::{CandidateProposal, validate_candidate};

    let unproved = CandidateProposal {
        id: "P1".into(),
        language: Language::Rattle,
        backend: Backend::RattleUnproved,
        strategy: "unproved_fast".into(),
        hypothesis: "skips ownership proof".into(),
        invariants: vec!["bit-exact".into()],
        source_code: "fn main() { let x: i32 = 1 + 2; }".into(),
    };
    let err = validate_candidate(&unproved, false)
        .expect_err("rattle-unproved MUST be rejected in strict mode");
    assert!(
        err.to_string().contains("rattle-unproved"),
        "unexpected error: {err}"
    );
    assert!(
        validate_candidate(&unproved, true).is_ok(),
        "rattle-unproved allowed in relaxed mode"
    );

    let proved = CandidateProposal {
        backend: Backend::RattleProved,
        ..unproved
    };
    assert!(
        validate_candidate(&proved, false).is_ok(),
        "rattle-proved allowed in strict mode"
    );
}

#[test]
fn run_token_tracker_isolates_runs_and_tracks_per_language() {
    use koval_evolve::ai_client::RunTokenTracker;

    let run_a = RunTokenTracker::new();
    let run_b = RunTokenTracker::new();

    run_a.record("rust", 1000, 400, false);
    run_a.record("blood", 1500, 600, true);
    run_b.record("zig", 800, 250, false);

    let snap_a = run_a.snapshot();
    let snap_b = run_b.snapshot();

    assert_eq!(snap_a.prompt_tokens, 2500);
    assert_eq!(snap_a.completion_tokens, 1000);
    assert_eq!(snap_a.repair_tokens, 2100);
    assert_eq!(snap_a.per_language["rust"].calls, 1);
    assert_eq!(snap_a.per_language["blood"].calls, 1);
    assert_eq!(snap_a.per_language["rust"].total_tokens(), 1400);
    assert_eq!(snap_a.per_language["blood"].repair_tokens, 2100);
    assert!(!snap_a.per_language.contains_key("zig"));

    assert_eq!(snap_b.total_tokens(), 1050);
    assert_eq!(snap_b.per_language["zig"].total_tokens(), 1050);
    assert!(!snap_b.per_language.contains_key("rust"));
}

#[test]
fn c_asan_catches_buffer_overflow_while_clean_c_and_cpp_pass_bit_exact() {
    use koval_core::compiler::{ToolchainStatus, compile_candidate_with_toolchain};

    let tc = ToolchainStatus::detect();
    if !tc.clang_available && !tc.gcc_available {
        return;
    }

    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    let c_cand = root.join("examples/kernels/c_candidate/src/main.c");
    let cpp_cand = root.join("examples/kernels/cpp_candidate/src/main.cpp");

    let tmp = std::env::temp_dir().join(format!("koval_c_asan_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let base_src = std::fs::read_to_string(&baseline).expect("read baseline");
    let base_art = compile_candidate_with_toolchain(
        &tmp.join("base"),
        "rf_c_test_base",
        Language::Rust,
        Backend::Llvm,
        &base_src,
        &tc,
        false,
    )
    .expect("compile rust baseline");

    let corpus = Corpus::generate(&CorpusConfig {
        seed: 1337,
        property_cases: 12,
        fuzz_cases: 16,
        max_payload_bytes: 512,
        custom_corpus_dir: None,
        profile: Default::default(),
    })
    .unwrap();
    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        2,
        15_000,
    )
    .expect("establish oracle");

    let c_backend = if tc.clang_available {
        Backend::Clang
    } else {
        Backend::Gcc
    };

    // 1. Clean C11 candidate MUST pass strict ASan+UBSan Gate 1 AND -O3 Gate 2 bit-exact
    let c_src = std::fs::read_to_string(&c_cand).expect("read c_candidate");
    let c_art = compile_candidate_with_toolchain(
        &tmp.join("c_clean"),
        "rf_c_clean",
        Language::C,
        c_backend,
        &c_src,
        &tc,
        false,
    )
    .expect("compile clean C");
    assert!(
        c_art.gate1_binary_path.is_some(),
        "strict C must emit dedicated ASan+UBSan Gate 1 binary"
    );
    let c_g1 = oracle.verify_gate1_with_policy(c_art.gate1_binary(), &corpus, Language::C, true);
    assert!(
        c_g1.passed,
        "clean C11 kernel must pass ASan+UBSan Gate 1 bit-exact: {:?}",
        c_g1.failure_reason
    );
    let c_rep = oracle.benchmark_gate2_with_quality(
        &c_art.binary_path,
        Some(&c_art.work_dir),
        Language::C,
        c_art.binary_bytes,
        &corpus,
        0,
        2,
        &ScoreWeights::default(),
        c_g1,
        Vec::new(),
        c_art.warning_count,
    );
    assert!(c_rep.gate1.passed && c_rep.telemetry.is_some());

    // 2. Clean C++20 candidate MUST also pass strict ASan+UBSan Gate 1 + -O3 Gate 2 bit-exact
    let cpp_src = std::fs::read_to_string(&cpp_cand).expect("read cpp_candidate");
    let cpp_art = compile_candidate_with_toolchain(
        &tmp.join("cpp_clean"),
        "rf_cpp_clean",
        Language::Cpp,
        c_backend,
        &cpp_src,
        &tc,
        false,
    )
    .expect("compile clean C++");
    let cpp_g1 =
        oracle.verify_gate1_with_policy(cpp_art.gate1_binary(), &corpus, Language::Cpp, true);
    assert!(
        cpp_g1.passed,
        "clean C++20 kernel must pass ASan+UBSan Gate 1 bit-exact: {:?}",
        cpp_g1.failure_reason
    );

    // 3. Buggy C candidate with heap buffer overflow MUST be caught by ASan in Gate 1!
    let oob_c_src = r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    uint8_t *p = (uint8_t *)malloc(4);
    if (!p) return 1;
    p[16] = 42; // deliberate heap-buffer-overflow caught by ASan
    printf("%u", (unsigned)p[16]);
    free(p);
    return 0;
}
"#;
    let oob_art = compile_candidate_with_toolchain(
        &tmp.join("c_oob"),
        "rf_c_oob",
        Language::C,
        c_backend,
        oob_c_src,
        &tc,
        false,
    )
    .expect("compile oob C");
    let oob_g1 =
        oracle.verify_gate1_with_policy(oob_art.gate1_binary(), &corpus, Language::C, true);
    assert!(
        !oob_g1.passed,
        "ASan+UBSan Gate 1 MUST catch heap-buffer-overflow in C candidate"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn zig_releasesafe_catches_overflow_while_clean_zig_passes_bit_exact() {
    use koval_core::compiler::{ToolchainStatus, compile_candidate_with_toolchain};

    let tc = ToolchainStatus::detect();
    if !tc.zig_available {
        return;
    }

    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    let zig_cand = root.join("examples/kernels/zig_candidate/src/main.zig");

    let tmp = std::env::temp_dir().join(format!("koval_zig_safe_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let base_src = std::fs::read_to_string(&baseline).expect("read baseline");
    let base_art = compile_candidate_with_toolchain(
        &tmp.join("base"),
        "rf_zig_test_base",
        Language::Rust,
        Backend::Llvm,
        &base_src,
        &tc,
        false,
    )
    .expect("compile rust baseline");

    let corpus = Corpus::generate(&CorpusConfig {
        seed: 2026,
        property_cases: 12,
        fuzz_cases: 16,
        max_payload_bytes: 512,
        custom_corpus_dir: None,
        profile: Default::default(),
    })
    .unwrap();
    let oracle = BaselineOracle::establish(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        Language::Rust,
        base_art.binary_bytes,
        &corpus,
        0,
        2,
        15_000,
    )
    .expect("establish oracle");

    // 1. Clean Zig 0.14 kernel passes Gate 1 (ReleaseSafe) AND Gate 2 (ReleaseFast) bit-exact
    let zig_src = std::fs::read_to_string(&zig_cand).expect("read zig_candidate");
    let zig_art = compile_candidate_with_toolchain(
        &tmp.join("zig_clean"),
        "rf_zig_clean",
        Language::Zig,
        Backend::ZigFast,
        &zig_src,
        &tc,
        false,
    )
    .expect("compile clean Zig");
    assert!(
        zig_art.gate1_binary_path.is_some(),
        "strict Zig ReleaseFast must emit dedicated ReleaseSafe Gate 1 binary"
    );
    let zig_g1 =
        oracle.verify_gate1_with_policy(zig_art.gate1_binary(), &corpus, Language::Zig, true);
    assert!(
        zig_g1.passed,
        "clean Zig kernel must pass ReleaseSafe Gate 1 bit-exact: {:?}",
        zig_g1.failure_reason
    );

    // 2. Deliberate integer overflow in Zig MUST trap under ReleaseSafe Gate 1!
    let ovf_zig = r#"const std = @import("std");
pub fn main() !void {
    var x: u8 = 250;
    const len_in = std.io.getStdIn().reader().readByte() catch 10;
    x = x + len_in; // checked add traps in ReleaseSafe
    try std.io.getStdOut().writer().writeByte(x);
}
"#;
    let ovf_art = compile_candidate_with_toolchain(
        &tmp.join("zig_ovf"),
        "rf_zig_ovf",
        Language::Zig,
        Backend::ZigFast,
        ovf_zig,
        &tc,
        false,
    )
    .expect("compile ovf Zig");
    let ovf_g1 =
        oracle.verify_gate1_with_policy(ovf_art.gate1_binary(), &corpus, Language::Zig, true);
    assert!(
        !ovf_g1.passed,
        "ReleaseSafe Gate 1 MUST reject trapping overflow in Zig candidate"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn arena_multilanguage_differential_e2e_and_mcp_arena_tool() {
    use koval_core::arena::ArenaConfig;
    use koval_core::compiler::ToolchainStatus;
    use koval_evolve::arena::run_arena;
    use koval_evolve::loop_engine::SecurityProfile;

    let tc = ToolchainStatus::detect();
    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");

    let tmp = std::env::temp_dir().join(format!("koval_arena_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let mut entries: Vec<(Language, Option<Backend>, PathBuf)> =
        vec![(Language::Rust, Some(Backend::Llvm), baseline.clone())];
    if tc.forge_available {
        entries.push((Language::Rust, Some(Backend::Forge), baseline.clone()));
    }
    if tc.blood_available {
        entries.push((
            Language::Blood,
            Some(Backend::Blood),
            root.join("examples/kernels/blood_candidate/src/main.blood"),
        ));
    }
    if tc.zig_available {
        entries.push((
            Language::Zig,
            Some(Backend::ZigFast),
            root.join("examples/kernels/zig_candidate/src/main.zig"),
        ));
    }
    if tc.clang_available || tc.gcc_available {
        entries.push((
            Language::C,
            None,
            root.join("examples/kernels/c_candidate/src/main.c"),
        ));
        entries.push((
            Language::Cpp,
            None,
            root.join("examples/kernels/cpp_candidate/src/main.cpp"),
        ));
    }

    let arena_cfg = ArenaConfig {
        target_name: "kv_hash_arena_e2e".into(),
        baseline_source: baseline.clone(),
        baseline_language: Language::Rust,
        languages: vec![
            Language::Rust,
            Language::Blood,
            Language::Zig,
            Language::C,
            Language::Cpp,
        ],
        workspace_dir: tmp.join("arena_ws"),
        security_profile: SecurityProfile::Strict,
        max_repair_attempts: 0,
        warmup_runs: 0,
        bench_runs: 2,
        bench_scale: 1,
        timeout_ms: 15_000,
        corpus: CorpusConfig {
            seed: 42,
            property_cases: 12,
            fuzz_cases: 12,
            max_payload_bytes: 256,
            custom_corpus_dir: None,
            profile: Default::default(),
        },
        weights: ScoreWeights::default(),
    };

    let report = run_arena(&arena_cfg, &AiConfig::from_env(true, None), &entries)
        .expect("multi-language arena should succeed");
    assert_eq!(report.entries.len(), entries.len());
    for e in &report.entries {
        assert!(
            e.gate1_passed,
            "arena entry {} ({}/{}) failed Gate 1: {:?}",
            e.id,
            e.language.as_str(),
            e.backend.as_str(),
            e.error
        );
    }
    let md = report.to_markdown();
    assert!(md.contains("KOVAL Arena"));
    assert!(md.contains("BIT-EXACT ✓"));

    // Verify MCP advertises koval_run_arena & koval_ingest_reviews
    let db = PathBuf::from(":memory:");
    let mut state = McpServerState::default();
    let list_req = json!({"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}});
    let list_resp = handle_jsonrpc_line(&list_req.to_string(), &db, &mut state).expect("list");
    let tools = list_resp["result"]["tools"].as_array().expect("tools");
    assert!(
        tools.iter().any(|t| t["name"] == "koval_run_arena"),
        "MCP tools/list must advertise koval_run_arena"
    );
    assert!(
        tools.iter().any(|t| t["name"] == "koval_ingest_reviews"),
        "MCP tools/list must advertise koval_ingest_reviews"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn security_filter_and_blood_package_caps_block_ambient_escapes() {
    use koval_core::compiler::{ToolchainStatus, compile_candidate_with_toolchain};
    use koval_core::contract::{CandidateProposal, validate_candidate};

    // 1. Static contract filter MUST block all Rust & Blood escape vectors
    let bad_rust_cases = [
        "use std::{io, env};\nfn main() { let _ = env::var(\"KOVAL_API_KEY\"); }",
        "use std::{fs, io};\nfn main() { let _ = fs::read(\"/etc/passwd\"); }",
        "fn main() { let _ = env!(\"KOVAL_API_KEY\"); }",
        "fn main() { let _ = option_env!(\"OPENAI_API_KEY\"); }",
        "fn main() { include!(\"/etc/passwd\"); }",
        "#[link(name = \"c\")] extern \"C\" { fn system(); }\nfn main() {}",
    ];
    for src in bad_rust_cases {
        let p = CandidateProposal {
            id: "P1".into(),
            language: Language::Rust,
            backend: Backend::Llvm,
            strategy: "escape_probe".into(),
            hypothesis: "must be rejected".into(),
            invariants: vec!["none".into()],
            source_code: src.into(),
        };
        assert!(
            validate_candidate(&p, false).is_err(),
            "Rust static filter MUST block: {src}"
        );
    }

    let bad_blood_cases = [
        "namespace b\npub fn main() { let _ = std.sys.Host; }",
        "namespace b\npub fn main() { let _ = std.sys.Random.u64(); }",
        "namespace b\npub fn main() { let _ = std.perf.now_ns(); }",
        "namespace b\npub fn main() { dbg(42); }",
        "namespace b\npub fn main() { let _ = std.os.args(); }",
        "namespace b\npub fn main() { let _ = std.ffi.Ptr.null(); }",
    ];
    for src in bad_blood_cases {
        let p = CandidateProposal {
            id: "P1".into(),
            language: Language::Blood,
            backend: Backend::Blood,
            strategy: "blood_escape".into(),
            hypothesis: "must be rejected".into(),
            invariants: vec!["none".into()],
            source_code: src.into(),
        };
        assert!(
            validate_candidate(&p, false).is_err(),
            "Blood static filter MUST block: {src}"
        );
    }

    // 2. Even if someone bypasses validate_candidate directly, Blood `package.blood` `caps: [.Stdio]`
    //    MUST refuse `.Env` / `.Fs` at compile time!
    let tc = ToolchainStatus::detect();
    if tc.blood_available {
        let tmp = std::env::temp_dir().join(format!("koval_blood_caps_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");

        let env_escape = r#"namespace cap_env_test
pub fn main() needs { std.sys.Stdio, std.sys.Env } fails { std.sys.IoError } {
    let _ = std.sys.Env.var("KOVAL_API_KEY")
    std.sys.Stdio.eprintln("leaked")
}
"#;
        let res = compile_candidate_with_toolchain(
            &tmp.join("cand_env"),
            "cap_env_test",
            Language::Blood,
            Backend::Blood,
            env_escape,
            &tc,
            false,
        );
        let err = res
            .expect_err(
                "Blood package.blood caps: [.Stdio] MUST refuse std.sys.Env at compile time",
            )
            .to_string();
        assert!(
            err.contains("capability") || err.contains("service_wiring") || err.contains(".Env"),
            "expected Blood capability rejection, got: {err}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[test]
fn candidate_runtime_and_compile_env_never_inherit_host_secrets() {
    // Without secrets in the environment there is nothing to leak, so it runs again with some.
    if std::env::var_os("KOVAL_API_KEY").is_none_or(|key| key != "planted") {
        let again = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "candidate_runtime_and_compile_env_never_inherit_host_secrets",
            ])
            .env("KOVAL_API_KEY", "planted")
            .env("GH_TOKEN", "planted")
            .env("USER", "planted")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&again.stdout);
        assert!(again.status.success() && out.contains("1 passed"), "{out}");
        return;
    }
    use koval_core::compiler::{ToolchainStatus, compile_candidate_with_toolchain};
    use koval_core::oracle::{RunPolicy, run_binary_once_with_policy};

    let tc = ToolchainStatus::detect();
    let tmp = std::env::temp_dir().join(format!("koval_env_iso_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // Compile a probe binary directly (bypassing contract.rs) that inspects runtime env vars AND compile-time option_env!
    let probe_src = r#"use std::io::{self, Write};
fn main() -> io::Result<()> {
    let has_home = std::env::var_os("HOME").is_some();
    let has_path = std::env::var_os("PATH").is_some();
    let has_user = std::env::var_os("USER").is_some();
    let has_api = std::env::var_os("KOVAL_API_KEY").is_some();
    let has_gh = std::env::var_os("GH_TOKEN").is_some();
    let ct_api = option_env!("KOVAL_API_KEY").is_some();
    let ct_gh = option_env!("GH_TOKEN").is_some();
    let count = std::env::vars_os().count();
    let out = format!(
        "home={has_home},path={has_path},user={has_user},api={has_api},gh={has_gh},ct_api={ct_api},ct_gh={ct_gh},count={count}"
    );
    io::stdout().write_all(out.as_bytes())
}
"#;
    let art = compile_candidate_with_toolchain(
        &tmp.join("env_probe"),
        "rf_env_probe",
        Language::Rust,
        Backend::Llvm,
        probe_src,
        &tc,
        false,
    )
    .expect("compile env probe");

    let run = run_binary_once_with_policy(&art.binary_path, b"", 10_000, RunPolicy::default())
        .expect("run env probe");
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(
        text.contains(
            "home=false,path=false,user=false,api=false,gh=false,ct_api=false,ct_gh=false"
        ),
        "isolated candidate must NOT inherit HOME/PATH/USER/API keys/GH_TOKEN: got `{text}`"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn blood_profile_returns_real_alloc_telemetry_and_gc_evicts_blood_v1_ws_cache() {
    use koval_core::compiler::{
        ToolchainStatus, compile_candidate_with_toolchain, gc_stale_workspace_artifacts,
    };

    let tc = ToolchainStatus::detect();
    if !tc.blood_available {
        return;
    }

    let root = repo_root();
    let blood_src =
        std::fs::read_to_string(root.join("examples/kernels/blood_candidate/src/main.blood"))
            .expect("read blood example");

    let tmp = std::env::temp_dir().join(format!("koval_blood_prof_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cand_dir = tmp.join("gen_1_P1_r0");
    std::fs::create_dir_all(&cand_dir).expect("mkdir");

    let art = compile_candidate_with_toolchain(
        &cand_dir,
        "rf_g1_p1_r0",
        Language::Blood,
        Backend::Blood,
        &blood_src,
        &tc,
        false,
    )
    .expect("compile Blood v0.0.24 candidate");

    // Verify Blood v0.0.24 cache was scoped inside `tmp/.blood_cache/v1/ws/`
    let ws_cache = tmp.join(".blood_cache/v1/ws");
    assert!(
        ws_cache.exists(),
        "Blood v0.0.24 cache must be scoped to workspace .blood_cache/v1/ws"
    );

    let wire = encode_frames(&[b"alpha=10;beta=20\n".to_vec()]);
    let prof = collect_hardware_profile(
        &art.binary_path,
        Some(&art.work_dir),
        Language::Blood,
        &wire,
        "",
        art.budget_warnings.clone(),
        15_000,
    );
    let summary = prof
        .blood_profile_summary
        .as_deref()
        .expect("blood profile must return real summary");
    assert!(
        !summary.contains("blood profile error"),
        "blood profile must succeed instead of failing: {summary}"
    );
    assert!(
        summary.contains("ALLOC:") || summary.contains("HEAP LIVE") || summary.contains("run (med"),
        "blood profile must contain real alloc/heap/run telemetry: {summary}"
    );

    // Verify rolling GC evicts the orphaned Blood v1/ws store once gen_1 is pruned on gen 4
    let gc = gc_stale_workspace_artifacts(&tmp, 4, 2, &[]);
    assert!(
        gc.removed_dirs >= 2,
        "GC must prune gen_1 dir AND orphaned Blood v1/ws cache dir"
    );
    let remaining_ws = std::fs::read_dir(&ws_cache)
        .map(|it| it.count())
        .unwrap_or(0);
    assert_eq!(
        remaining_ws, 0,
        "orphaned Blood v1/ws store must be evicted by GC"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_ingest_reviews_learns_coderabbit_patterns_anonymized() {
    let tmp = std::env::temp_dir().join(format!("koval_mcp_ingest_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let db = tmp.join("ingest.db");
    let mut state = McpServerState::default();

    let req = json!({
        "jsonrpc": "2.0",
        "id": 77,
        "method": "tools/call",
        "params": {
            "name": "koval_ingest_reviews",
            "arguments": {
                "target_name": "audit_kernel",
                "db_path": db.to_string_lossy(),
                "anonymize": true,
                "reviews_json": serde_json::to_string(&json!([
                    {"path": "src/a.rs", "body": "DoS: unbounded Vec allocation from sparse max_id in https://github.com/org/private/blob/main/src/a.rs"},
                    {"path": "src/b.rs", "body": "Secret leak: child process inherits KOVAL_API_KEY env var"},
                    {"path": "src/c.blood", "body": "Integer overflow truncation and silent error swallowing"}
                ])).unwrap()
            }
        }
    });
    let resp = handle_jsonrpc_line(&req.to_string(), &db, &mut state).expect("resp");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("\"matched_comments\": 3"),
        "expected 3 matched comments: {text}"
    );
    assert!(
        text.contains("anti_dos_unbounded_alloc") && text.contains("secret_env_leakage"),
        "expected classified categories: {text}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_still_answers_to_the_old_tool_names() {
    let tmp = koval_core::sandbox::PrivateDir::new("mcp_old_names").unwrap();
    let mut state = McpServerState::default();
    let mut call = |name: &str| {
        let req =
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name}});
        handle_jsonrpc_line(&req.to_string(), &tmp.path().join("absent.db"), &mut state).unwrap()
    };
    let old = call("redforge_query_memory");
    assert_eq!(old["result"]["isError"], false);
    assert_eq!(old, call("koval_query_memory"));
    assert_eq!(call("redforge_unknown")["error"]["code"], -32602);
}
