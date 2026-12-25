#![forbid(unsafe_code)]

use redforge_core::ai_client::AiConfig;
use redforge_core::compiler::compile_candidate;
use redforge_core::contract::{Backend, Language, extract_json_object, parse_and_validate_batch};
use redforge_core::corpus::{Corpus, CorpusConfig, encode_frames};
use redforge_core::loop_engine::{
    LoopConfig, ProgressEvent, run_evolution_loop_with_progress, validate_repair_identity,
};
use redforge_core::mcp::{McpServerState, handle_jsonrpc_line};
use redforge_core::memory::EvolutionaryMemory;
use redforge_core::oracle::{BaselineOracle, ScoreWeights, run_binary_once};
use redforge_core::profiler::collect_hardware_profile;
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
fn e2e_dry_run_evolution_and_shrinker_rejection() {
    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    assert!(
        baseline.exists(),
        "baseline kernel missing at {}",
        baseline.display()
    );

    let tmp = std::env::temp_dir().join(format!("redforge_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tmp");

    let db_path = tmp.join("e2e_memory.db");
    let cfg = LoopConfig {
        target_name: "e2e_kv_kernel".into(),
        baseline_source: baseline.clone(),
        baseline_language: Language::Rust,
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
        security_profile: redforge_core::loop_engine::SecurityProfile::Strict,
        output_language: redforge_core::loop_engine::OutputLanguage::Auto,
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
    let corpus = Corpus::generate(&cfg.corpus);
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
    let ws = repo_root().join(format!(".redforge_ws_test_{}", std::process::id()));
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
    let tmp = std::env::temp_dir().join(format!("redforge_prof_1mb_{}", std::process::id()));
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
    let tmp = std::env::temp_dir().join(format!("redforge_wd_shrink_{}", std::process::id()));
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

    let corpus = Corpus {
        seed: 1,
        frames: vec![b"frame_one".to_vec(), b"frame_two_dropped".to_vec()],
    };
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
    assert!(
        g1.shrunk_counterexample_hex.is_some(),
        "shrinker must not return None when candidate emits fewer frames"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_validates_security_ignores_notifications_and_caches_oracle() {
    let tmp = std::env::temp_dir().join(format!("redforge_mcp_test_{}", std::process::id()));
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
            "name": "redforge_evaluate_candidate",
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
                "name": "redforge_evaluate_candidate",
                "arguments": {
                    "baseline_path": baseline.to_string_lossy(),
                    "candidate_code": good_code,
                    "language": "rust",
                    "backend": "llvm",
                    "record_memory": false
                }
            }
        })
    };

    let r1 = handle_jsonrpc_line(&good_req(2).to_string(), &db, &mut state).expect("r1");
    let t1 = r1["result"]["content"][0]["text"].as_str().unwrap_or("");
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

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(".redforge_mcp_tmp");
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
        .find(|t| t["name"] == "redforge_run_evolve")
        .expect("redforge_run_evolve present");
    let evolve_props = evolve_tool["inputSchema"]["properties"]
        .as_object()
        .expect("evolve properties");
    for key in [
        "persistent",
        "security_profile",
        "output_lang",
        "corpus_profile",
        "gc_keep_window",
        "bench_scale",
        "max_repairs",
    ] {
        assert!(
            evolve_props.contains_key(key),
            "redforge_run_evolve schema must advertise `{key}`"
        );
    }

    assert!(
        tools
            .iter()
            .any(|t| t["name"] == "redforge_clean_workspace"),
        "tools/list must advertise redforge_clean_workspace"
    );

    let eval_tool = tools
        .iter()
        .find(|t| t["name"] == "redforge_evaluate_candidate")
        .expect("redforge_evaluate_candidate present");
    let eval_props = eval_tool["inputSchema"]["properties"]
        .as_object()
        .expect("eval properties");
    assert!(eval_props.contains_key("security_profile"));
    assert!(eval_props.contains_key("bench_scale"));
}

#[test]
fn e2e_relaxed_security_profile_and_graceful_partial_cancellation() {
    use redforge_core::loop_engine::{
        OutputLanguage, SecurityProfile, run_evolution_loop, run_evolution_loop_cancellable,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let root = repo_root();
    let baseline = root.join("examples/kernels/rust_baseline/src/main.rs");
    let tmp = std::env::temp_dir().join(format!("redforge_v110_e2e_{}", std::process::id()));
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
    let strict_res =
        run_evolution_loop(&base_cfg(SecurityProfile::Strict, 1, "ws_strict"), &ai_file);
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
    assert!(partial.best_source_code.is_some());

    // OutputLanguage::Blood preservation across beam_width=1 truncation (when Blood v0.0.22 is installed)
    let tc = redforge_core::compiler::ToolchainStatus::detect();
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
                    "hypothesis": "blood v0.0.22 bit-exact implementation",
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
        let out_blood =
            run_evolution_loop(&cfg_blood, &AiConfig::from_env(false, Some(mixed_file)))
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
