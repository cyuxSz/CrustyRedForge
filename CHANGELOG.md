# Changelog

## Unreleased
- A win has to repeat every part of the goal in the second duel of `sweep`, and a memory goal is never met with figures from before that duel. `koval program` also counts a wrong answer in the runs that measure memory, compares written numbers digit by digit and accepts an empty file as an answer.
- A budget mark also notices empty folders, names that are not valid text and the values passed with `--pass-env` (only their fingerprint is saved). It has to be kept outside `--files`, a failed save leaves the old one whole, and memory counts from the first mark that could measure it.
- `koval hotspots` keeps functions with the same name apart, follows the processes a program starts and says when it leaves some out. Each run under Valgrind has its own limit, `--valgrind-timeout-ms`, of 10 minutes.
- `koval js` finds Node on Windows.
- Folders, locks and Blood caches of earlier versions are respected and cleaned too.
- `koval program` can compare PNG, PPM and PGM pictures by their pixels: `--picture-max` limits the largest difference of a color and `--picture-average` the average. With `--picture-max 0` only the compression may change. Without them every byte still has to be the same.
- `koval hotspots` (`koval_hotspots` over MCP) shows which functions of a program take the most work, memory and size, and the most that improving each one could save.
- `koval budget` (`koval_budget` over MCP) saves the size, memory and time of a program and fails when a later build needs more than the limit and the noise explain.
- `koval program` compares two builds of any program with its own arguments, input and files. Both have to end with the same code and write the same, or stay within a tolerance you declare. Then it compares time, startup, memory and size. It fails when the new one is worse for the goal, or when there is no output to compare. Over MCP it is `koval_compare_programs`.
- `evolve`, `arena`, `evaluate`, `sweep` and their MCP tools accept a goal (`speed`, `memory`, `size` or `balanced`) and limits. For example, `--goal memory --min-gain 30 --max-slower 5` only accepts a program that uses at least 30% less memory and is proven to be at most 5% slower.
- A change of peak memory below 256 KB counts as noise. The limit was only 5%, which two runs of the same small program often pass.
- Peak memory is measured again on Windows, also for programs that end at once. It always came out as zero before, after waiting for the whole time limit.
- The sweep of compiler options uses shorter names, which the linker of Windows could refuse in a long folder. When a path is still too long, the error says so.
- `doctor` measures a small program before it says that Windows can measure memory.
- `evaluate` says what it is doing and prints a short summary. The full result needs `--json`; the old `redforge evaluate` still prints it.
- `memory` no longer creates a database when there is none, and every option has an explanation in `--help`.
- CI builds and tests on Windows and fails if memory is not measured there.
- **New name:** the project is now KOVAL, the crates are `koval-*` and the command is `koval`. Nothing to migrate: `redforge` still runs the new command, `REDFORGE_*` variables and `redforge_*` MCP tools still answer, an existing `redforge_memory.db` keeps being used and `clean` still recognizes the old folders.
- Search corpora cover byte, length, integer, line ending and UTF-8 boundaries within the existing frame budget. Duels exclude search inputs and incompatible generated boundaries have a deterministic fallback.
- Gate 1 reduces and replays stateful counterexamples under time, execution and output limits, preserving single-frame hex and storing sequences separately in JSON and SQLite.
- Divergence feedback reports zero-based frame and payload or header offsets plus validated hexadecimal bytes or end-of-stream markers.
- MCP advertises tool annotations and marks execution errors with `isError` while returning candidate rejections as ordinary results.
- An explicit dry run selects built-in examples even when a batch file is supplied.
- C and C++ reject restricted identifiers even as pointers and limit includes to listed standard headers.
- Rust rejects macro substitutions that hide paths, invocations or attributes, sensitive macro arguments and external crate declarations.
- Zig rejects all of `std.posix` and escaped identifiers that could hide module names.
- C, C++, Rust and Zig reject checks for review or benchmark build settings.
- Repair prompts use failure metadata or up to 4 KiB of redacted compiler diagnostics. Candidate text is labelled and bounded locally.
- Compilers and profile merges have a 120-second deadline and output caps. Linux applies 4 GiB data and file limits with `prlimit` when available.
- Unix supervision terminates process groups on interruption, timeout, excess output or lingering pipes.
- Inside bubblewrap, a fork probe controls whether a 512-task limit applies.
- Inside bubblewrap a run has no capabilities even under root, no access to the terminal of the caller and no room to leave files in `/dev`. Files kept in memory are limited to 1 MiB each.
- `clean` and MCP check workspace ownership before removing builds, including `g25_*` directories. A folder that already held files is never marked as ours.
- `setup blood` installs Blood 0.0.24.
- The arena repeats the duel of its leader on other inputs before naming a winner, like `evolve` and `sweep`.
- No language may use threads, so elapsed times compare the same thing. Rust already refused them; now C, C++, Zig and Go do too.
- C, C++ and Zig make their checked and optimized builds at the same time.
- Timed inputs stay in one file instead of also in memory, and JavaScript writes each job once.
- `evaluate` and its MCP tool settle the result with a duel on new inputs, and report the digest of the original's code next to the digest of its answers.
- The command line and MCP share their defaults: 3 generations, 7 timed runs and the standard corpus. MCP accepts `timeout_ms`, `beam_width`, `bench_runs`, `max_repairs` and `corpus_profile` where they apply.
- MCP measures the original again when the mode, compiler or options change, and after a clean.
- Missing instruction counters count as unchanged instead of repeating the time gain, so scores drop on machines without `perf`.
- Reports leave the 95th percentile out with fewer than 20 runs.
- The Blood cache of a workspace inside a repository moves from the shared temporary folder to the cache of the account.
- CI pins its actions and Rust version, and fails if a compiler or the isolation its tests need is missing.
- Memory and counters come from lines with a random tag, so a candidate cannot print its own, and both kinds of cores are added on hybrid processors.
- Duels time the requested scale when it fits, measure memory three times on each side and report both absolute times.
- With eight or more user examples, one of every four is kept for the duel.
- When several candidates compete, the best repeats its duel on other inputs before it wins.
- `sweep` tries one build option at a time and then combines the ones that win alone. The profiles are now `target_cpu_native`, `lto_fat`, `panic_abort`, `pgo` and `combined`.
- Misspelled options are refused with the valid values, and `--entry` accepts Windows drive letters.
- `evaluate` exits with an error when the candidate fails, and so does any report that cannot be written.
- An evolution says how it ended: improved, no improvement, output language not met or cancelled. The original is never exported as a champion.
- Two runs cannot share a work directory at the same time, `sweep` included, and `clean` keeps the folders of runs that are still going.
- The model only receives the rules of the languages it may answer in.
- JavaScript runs name no winner when timed inputs repeat, drop invented inputs that only make the original fail, and compare exceptions during warm-up.
- Known failures are ordered by when they last happened and include those learned from reviews.
- `setup` compares an existing Zig or Go folder with the verified release and replaces it if it differs.
- Windows peak memory measurement clears the environment of both PowerShell and the measured process.
- Strict model and batch runs require working bubblewrap unless explicitly allowed with `--allow-unsandboxed` or MCP `allow_unsandboxed: true`.
- MCP measurements report `sandbox` and `sandbox_warning`, including on errors.
- Scaled benchmarks and duels generate distinct frames and preserve the size and share of custom examples.
- JSON batches reject duplicate candidate IDs, and each build has its own directory and binary name.
- Only duel winners can verify optimization rules. Earlier records, imported advice and manual MCP entries remain available as hints.
- Custom corpora report the number of examples and stop before compilation on missing, empty or unreadable input. Evaluation and MCP accept a corpus directory.
- Arena reports include failed requests and their reasons so `--require-all` catches missing results.
- `run_arena_cancellable` tells its progress entry by entry and can be stopped: it keeps what it measured and names no winner.
- Missing peak RSS contributes zero gain and is marked unavailable. Failed runs supply no memory measurement.
- Evolution compares all distinct finalists by confirmed score, using the lower confidence bound for time-only searches.
- Model generation requires a nonblank `KOVAL_API_KEY`. Use `--dry-run` for offline examples. MCP keeps them as its default and now says so in every result.
- **Results you can trust:** a finalist has to beat the original in a duel, in turns and on fresh inputs, and every speedup comes with its 95% interval. The compiler flag sweep is settled the same way. A program does not win against itself.
- **Isolation by need:** inside `bwrap` a candidate starts from an empty root and sees only the system libraries, its program and its input. `blood profile` runs under the same rules on a private copy of the package. A run can no longer read home folders, the project or `/etc`.
- **Modules:** the core has no network, database or model. `ai` and `js` are optional features of the CLI.
- **`koval modules` and `koval setup`:** say which compilers are missing and install them from their official source, checked by SHA-256, only after a yes.
- **Go** as a language, and **JavaScript** as an experimental module (`koval js`).
- **MCP:** `koval_modules`, `koval_setup` and `koval_compare_javascript`; the arena declares `bench_runs`. An installer can no longer write into the protocol's output.
- **App:** an arena tab with the margin of error of every duel, a tab with the state of the compilers, and the champion's confirmation after each cycle.
- **Fixes:** a process left holding a pipe is reported as such instead of as a missed deadline, and the output of a candidate has a limit.
- **Documentation:** the arena tables are written from a measured report, and a test fails if they differ. Go is now in the table and in the CI arena.
- **CI:** every test, the app included, runs on each pull request.

## v1.6.0
- **Gate 2.5 — Automated Compiler Flag & 2-Stage PGO Recompilation Sweep (`gate25.rs`, `koval sweep`, MCP tool #9 `koval_gate25_sweep`):**
  - Evaluates safe recompilation permutations on any winning Rust champion without raw `asm!`: `default_release`, `target_cpu_native` (`-C target-cpu=native`), `lto_fat_native` (`lto="fat"`, `panic="abort"`, `-C target-cpu=native`), and 2-stage corpus-trained `pgo_native` (`-C profile-generate` → `llvm-profdata merge` → `-C profile-use` with `env_clear()` training), re-verifying **100% Bit-Exact SHA-256** after every permutation.
  - Auto-detects `llvm-profdata` in `PATH`, versioned LLVM installs, and `rustc --print sysroot` (`rustup component add llvm-tools`), skipping `pgo_native` cleanly when absent.
  - Live verified on `kv_hash_baseline` (`496 frames × 12`, `SHA-256: 8947bd4462660cb5`): `lto_fat_native` achieved **1.31×** (`80.717 ms → 61.470 ms`, `-8.0%` Peak RSS, `-9.6%` binary size) and `pgo_native` achieved **1.17×** (`69.004 ms`), all 4/4 bit-exact with zero code modifications.
- **GitHub Actions CI with real PGO (`.github/workflows/evolve.yml`):** Provisions `components: llvm-tools` in `dtolnay/rust-toolchain@stable`, runs live `koval sweep`, cleans `.koval_sweep_tmp`, and uploads `gate25_sweep.{md,json}` artifacts alongside `arena_report.{md,json}` and `koval_memory.db` (`39/39` workspace tests).

## v1.5.0
- **Full Blood `v0.0.23` Upgrade & Compiler-Enforced Capability Sandbox (`compiler.rs`, `adapters.rs`, `examples/kernels/blood_candidate/`):**
  - Every generated Blood candidate `package.blood` now declares `caps: [.Stdio]` and `test_caps: []`, closing filesystem, network, process, environment, clock, random, DB, host, and FFI escapes at compile time (`blood-caps[.Stdio]+check`).
  - Scopes Blood `v0.0.23`'s workspace store (`BLOOD_CACHE_DIR` + `BLOOD_CACHE_MAX_GB=2`) per workspace (automatically routing outside git checkouts into a workspace-hashed temp directory to satisfy Blood `v0.0.23`'s checkout guard) and adds origin-file (`physical_path`) orphan eviction to `gc_stale_workspace_artifacts` and `clean_workspace`.
  - Passes `--no-color` / `NO_COLOR=1` across Blood `v0.0.23` invocations and filters non-actionable legacy cache advisories from Gate 1.5 warning counts.
- **Hardened Gate 0 Security Filter & Full Secret/Env Isolation (`contract.rs`, `oracle.rs`, `profiler.rs`, `compiler.rs`, `adapters.rs`):**
  - Expanded static scanner (`contract.rs`) to 36 banned tokens with strict Blood `std.sys.*` allowlisting (only `std.sys.Stdio` and `std.sys.IoError`), blocking `std.perf`, `dbg(`, `std.os`, `std.ffi`, `std.Unsafe`, `@export`, `@c_fn`, `@objc`, `@ptr`, plus Rust grouped `use std::{io, env}`, `env!`, `option_env!`, `include!`, `asm!`, `global_asm!`, `#[link`, `#[no_mangle]`, `#[export_name`, and `#[path`.
  - Enforced `Command::env_clear()` (+ `bwrap --clearenv` with resolved absolute paths) on every candidate run in `oracle.rs` and `profiler.rs`, and `strip_secret_env_vars` on every compiler and `blood profile` invocation so host API keys/tokens can never leak into untrusted candidates or build macros.
- **Fixed Real `blood profile` Telemetry (`profiler.rs`, `arena.rs`):**
  - Updated `collect_blood_profile_summary` to pass `<ENTRY>` from `package.blood` (fallback `--bin`) with `--release --alloc --heap-live --no-checksum --runs 1 --warmup 0`, capturing real wall time, `ALLOC:`, `HEAP LIVE`, `LoopTrap`, `spills=`, and `traps=` telemetry, surfacing explicit errors instead of hiding failures as `None`, and exposing `blood_profile_summary` on `ArenaEntry`.
- **Fixed Invalid Blood Rules in AI Prompts & `AGENTS.md` (`AGENTS.md`, `adapters.rs`, `docs/BLOOD_FORGE_GUIDE.md`):**
  - Removed the two hallucinated rules (`std.collections.Vec` — `Vec` is in prelude / `std.Vec<T>`; `.to_usize()` — Blood indices/lengths are `u64` with `.to_u8()`/`.to_u32()`/`.to_u64()`/`.to_i64()`), documented `std.SecureMap` and `blood rewrite --pass`, and integrated defensive security & hardware bottleneck discipline into `AGENTS.md`.
- **Automated PR / CodeRabbit Review Ingestion Engine (`review_ingest.rs`, `koval ingest-reviews`, `koval_ingest_reviews`):**
  - Added a 12-category generalized security & systems review taxonomy (`REVIEW_TAXONOMY`), embedded all 12 Gate 1.5 invariants into AI prompts (`ai_client.rs`), and added CLI (`koval ingest-reviews`) + MCP (`koval_ingest_reviews`) ingestion with URL/path anonymization into SQLite `verified_rules` & `dead_ends`.
- **Dogfood #5 — Chained 3-Generation Self-Optimization of `review_ingest.rs` (7.93× speedup, beats C17 `-O3`):**
  - Chained `Gen 0 (291.45 ms)` → `Gen 2 ([u16; 256] register, 155.29 ms, 1.88×)` → `Gen 3a (flat Aho-Corasick DFA, 40.50 ms, 7.20×)` → `Gen 3b (compact u16 4×-unrolled branchless ASCII-folding DFA, 36.76 ms, 7.93×)` while rejecting a naive zero-alloc Gen 1 hypothesis (`780.61 ms`, 0.37×) via Gate 2, beating C17 `-O3` (`40.99 ms`, 7.11×) in `#![forbid(unsafe_code)]` Rust with 100% SHA-256 bit-exactness (`a46e52ada353dff0`).
- **Expanded Regression Suite (`38/38` tests passing):** Added 6 new unit & E2E tests covering Blood `caps: [.Stdio]` enforcement, `env_clear()` + secret-stripping isolation, live `blood profile` + `v1/ws` GC eviction, anonymized CodeRabbit MCP review ingestion, and Aho-Corasick DFA equivalence / false-positive immunity.

## v1.4.0
- **Multi-language Differential Benchmark & Token-Economics Arena (`arena.rs`, `koval arena`, `koval_run_arena`):** Compare Rust (Forge + LLVM), Blood `v0.0.22`, Zig `0.14.0`, C17, C++20, and Rattle head-to-head against a single immutable SHA-256 baseline oracle, exporting Markdown & JSON reports with latency, speedup, Peak RSS, binary size, safety guarantee, AI tokens (prompt/completion/repair), and `speedup / 1k tokens`.
- **Tier 2 Rattle Adapter (`adapters.rs`, `contract.rs`):** Added Linux x86_64 `RattleAdapter` supporting `rattle-proved` (compile-time ownership proof) vs `rattle-unproved`, strictly rejecting `rattle-unproved` under `--security-profile strict`.
- **Bit-exact multi-language reference kernels (`examples/kernels/`):** Added zero-warning `c_candidate/src/main.c` (C17 `ASan+UBSan → -O3`), `cpp_candidate/src/main.cpp` (C++20 `ASan+UBSan → -O3`), and `zig_candidate/src/main.zig` (Zig `0.14.0` `ReleaseSafe → ReleaseFast`), all verified bit-exact against `rust_baseline`.
- **Dogfood #4 — Cross-Language Arena Discovery inside `compiler.rs` (7.16× speedup):** Running `koval arena` on [`count_compiler_warnings`](crates/koval-core/src/compiler.rs) revealed C17 (`18.14 ms`, 7.02×) and Zig (`31.62 ms`, 4.03×) outpacing two-pass line splitting. Backporting a single-pass 32-byte SWAR anchor-jumping scanner (`b'w'`) with UTF-8 whitespace parity achieved **`17.79 ms` (7.16× faster than `127.31 ms` baseline)** in `#![forbid(unsafe_code)]` Rust — outperforming C17 `-O3` while preserving 100% bit-exactness across 499 security/diagnostic frames.
- **CI, Devcontainer & Cloud parity (`.github/workflows/evolve.yml`, `.devcontainer/`, `cloud/kaggle_runner.ipynb`):** Provisioned Zig `0.14.0` alongside Rust, Forge, Blood `v0.0.22`, Clang, and GCC; added live 6-way `koval arena` verification + Markdown/JSON artifact uploads; expanded regression suite to **32/32 tests** (19 unit + 13 E2E).

## v1.3.0
- **Pluggable `LanguageAdapter` architecture (`adapters.rs`, `contract.rs`, `compiler.rs`):** Replaced hardcoded Rust/Blood branching with a unified `trait LanguageAdapter` supporting 6 languages (`Rust`, `Blood`, `Zig`, `C`, `Cpp`, `Rattle`) and 9 backends (`forge`, `llvm`, `blood`, `zig-safe`, `zig-fast`, `clang`, `gcc`, `rattle-proved`, `rattle-unproved`) plus `--explore <csv>` multi-language exploration.
- **Tier 1 Zig & C/C++ Two-Stage Safety Pipelines (`adapters.rs`, `oracle.rs`):**
  - **Zig:** Compiles Gate 1 with `-OReleaseSafe` (bounds/overflow traps) and Gate 2 with `-OReleaseFast -fstrip` in `strict` mode, verifying SHA-256 bit-exactness on both binaries.
  - **C / C++:** Compiles Gate 1 with `-O1 -g -Wall -Wextra -fsanitize=address,undefined` (with automatic `gcc`/`g++` ASan fallback when `clang` lacks `libclang_rt.asan`) and Gate 2 with `-O3 -DNDEBUG -s`, verifying SHA-256 bit-exactness on both.
  - **P0 Sandbox Policy Fix (`oracle.rs`):** Added per-adapter `RunPolicy` disabling `RLIMIT_AS=2 GiB` for ASan shadow memory, Zig, and Rattle while keeping `bwrap --unshare-net`, `prlimit --cpu`, and Gate 1.5 Peak RSS anti-DoS enforcement.
- **Audit Hardening & Per-Run Tokenomics (`loop_engine.rs`, `ai_client.rs`, `compiler.rs`):**
  - Replaced `.expect("worker thread panicked")` on candidate worker joins with isolated error recovery.
  - Replaced global token counters with per-run `RunTokenTracker` tracking `prompt_tokens`, `completion_tokens`, `repair_tokens`, and `per_language: BTreeMap<String, LangTokenStats>`.
  - Removed hardcoded `"blood-0.0.22"` compiler label in favor of dynamically probed version output; added `: warning:` counting for Clang/GCC/Zig; included `_r{attempt}` in ephemeral crate names (`rf_g{G}_{id}_r{A}`) and fixed `clean_workspace --keep-shared-cache` directory sweeping.
- **Native GPU UI Parity (`koval-ui`):** Added `ZIG`, `C/C++`, and `RATTLE` toolchain badges, `CORPUS: STD|SEC|STRESS` toggle, 6-language `OUT:` selector, `CLEAN` workspace button, Gate 1.5 `WARN ×N` / `[ANTI-DOS]` alerts, `safety_guarantee` tags, and per-run AI token counters.

## v1.2.0
- **Rolling 2-generation artifact GC & internal build cleaner (`compiler.rs`, `loop_engine.rs`, `koval-cli`, `mcp.rs`):** Added sliding-window cleanup (`--keep-gens 2` by default) that automatically deletes candidate build folders and `.shared_target/release{,/deps}/rf_g<G>_*` artifacts older than `gen - keep_window` while strictly preserving `baseline/`, active beam champions, `best_for_output_lang`, SQLite DBs, and user source files. Added `koval clean` CLI command (`--keep-shared-cache`) and `koval_clean_workspace` MCP tool.
- **Dogfood #3 — Branchless digital-logic decoder + SWAR 8-byte fast-path (`contract.rs`, `AGENTS.md`, `ai_client.rs`):** Self-optimized [`contract.rs`](crates/koval-core/src/contract.rs) with a 256-bit `[u64; 4]` identifier register decoder, `[u8; 256]` action class decoder, and 8-byte SWAR Mycroft bit-parallel gates + `CTZ` priority encoder (**3.11× / -67.9% latency**, `96.09 ms → 30.86 ms` in safe `#![forbid(unsafe_code)]` Rust, outperforming `unsafe` SSE2 16-byte SIMD `32.61 ms` on real source/JSON inputs). Documented the digital-logic decoder/MUX/SWAR playbook in `AGENTS.md` and `ai_client.rs`.
- **Gate 1.5 code quality & anti-DoS scoring (`compiler.rs`, `oracle.rs`, `loop_engine.rs`):** Counts actionable compiler warnings (`-2 pts` each, capped at `-10`), penalizes severe Peak RSS regressions (`>2.5×` baseline, `-25 pts` anti-DoS guard), and reports Gate 2 latency `jitter_pct`.
- **Adversarial corpus profiles & cached Gate 1/2 wires (`corpus.rs`, `oracle.rs`, `koval-cli`, `mcp.rs`):** Added `--corpus-profile standard|security|stress` injecting Unicode bidi/tags/C1, ANSI escape, path/delimiter, sparse-ID (`10_000_000`, `u64::MAX`), and 32 KiB streaming probes. Pre-encoded Gate 1/2 wires and cached shared `TempInputFile` descriptors inside `BaselineOracle` to eliminate redundant temp writes across `--persistent` rounds.
- **Target-scoped SQLite memory & adaptive exploration (`memory.rs`, `ai_client.rs`, `loop_engine.rs`):** Added `top_rules_for_target` (prioritizing target-specific wins before global rules) and `recent_dead_ends_for_target` (eliminating cross-project dead-end contamination), plus stagnation-adaptive temperature (`0.25 → 0.42 → 0.58 → 0.72`) and anti-DoS/no-silent-skip invariants in prompts.
- **Regression test suite (`27/27` passing):** Added unit and E2E tests covering target-scoped SQLite queries, adversarial corpus profiles, warning counter, rolling 2-gen GC & `clean_workspace` preservation guarantees, Gate 1.5 warning/anti-DoS penalties, adaptive temperature, and updated MCP schemas (`corpus_profile`, `gc_keep_window`, `koval_clean_workspace`).

## v1.1.0
- **End-to-end `--security-profile relaxed` & baseline safety (`ai_client.rs`, `loop_engine.rs`, `mcp.rs`, `koval-cli`):** Propagated `allow_unsafe_rust` through `generate_candidates`, `repair_candidate`, baseline compilation, MCP `koval_evaluate_candidate`, and CLI `evaluate` (`--security-profile`, `--bench-scale`), fixing the P0 block that previously rejected relaxed candidates before compilation.
- **Complete MCP `tools/list` schema & dynamic versions (`mcp.rs`, `koval-cli`, `koval-ui`, `Cargo.toml`):** Exposed `persistent`, `security_profile`, `output_lang`, `bench_scale`, and `max_repairs` on `koval_run_evolve` and `security_profile`/`bench_scale` on `koval_evaluate_candidate`; keyed the MCP oracle cache by `(baseline_path, sha256, bench_scale)`; replaced every hardcoded version string across CLI, MCP, and UI with `env!("CARGO_PKG_VERSION")`; inherited workspace `authors` and `repository` across all crates for zero Cargo warnings.
- **Persistent `--output-lang` champion preservation & graceful `Ctrl+C` (`loop_engine.rs`, `koval-cli`):** Tracked `best_for_output_lang` across all generations (protecting its `work_dir` from cleanup even when `beam.truncate()` evicts it) and added cooperative `Ctrl+C` signal handling (`ctrlc`) returning and exporting the best partial champion on mid-run stop.
- **Lexer-aware zero-alloc security scanner & raw-byte JSON extractor (`contract.rs`):** Integrated the dogfooded single-pass `[u16; 256]` first-byte dispatch scanner (**3.8× / -73.8% latency**) that skips line/nested-block comments, raw/regular string literals, and char literals without confusing Rust lifetimes, while expanding forbidden tokens to Blood ambient I/O & FFI (`std.sys.Fs`, `std.sys.Env`, `std.sys.Net`, `std.sys.Process`, `std.sys.Clock`, `extern`) and Rust `std::fs`, `std::os`, `std::thread::sleep`, `include_str!`.
- **Internal optimizer speedups & `dead_ends` deduplication (`oracle.rs`, `profiler.rs`, `memory.rs`):** Shared a single `TempInputFile` across Gate 2 warmup, benchmark, and hardware profiling runs (eliminating per-iteration input clones and writer threads), switched `find_and_shrink_mismatch` to zero-copy `decode_frame_slices`, added `idx_dead_ends_target`, and deduplicated repeated `dead_ends` rows in SQLite.
- **Regression test suite (`21/21` passing):** Added unit and E2E tests for lexer-aware comment/literal immunity, Blood ambient I/O & FFI rejection, MCP `tools/list` schema + dynamic `serverInfo.version`, `--security-profile relaxed` end-to-end, graceful partial cancellation, `dead_ends` deduplication, and `--output-lang` preservation under `beam_width = 1`.

## v1.0.4
- **Self-hosted optimization of `corpus.rs`:** Replaced per-record `u64::to_string()` and cloning `decode_frames` with a 20-byte stack decimal formatter (`push_u64_ascii`), zero-copy `decode_frame_slices`, and a reusable shrinker scratch buffer (**-26.2% latency**, `32.02 ms → 23.65 ms`, `+15.6 pts` under Forge native).
- **Refreshed branding & multi-language docs:** Added Option F Bayer-dithered assets, native UI preview (`koval-ui`), architecture diagram, MIT `LICENSE`, `CONTRIBUTING.md`, and 5-language READMEs (`en`, `es`, `pt-BR`, `zh`, `ja`).

## v1.0.3
- **Persistent mode, Security Profiles & Target Output Language (`loop_engine.rs`, `koval-cli`, `koval-ui`):** Added `--persistent` (`patience = 8`, `min_delta = 0.25`, up to `max(generations, 25)` rounds), `--security-profile strict|relaxed`, and `--output-lang auto|rust|blood`, plus balanced cross-language binary-size clamping in `compute_score_delta` and a Bayer-dithered liquid-blood beam UI in `koval-ui`.

## v1.0.2
- **Workspace isolation, shared target cache & cleanup (`compiler.rs`, `loop_engine.rs`):** Generated `Cargo.toml` manifests now declare an empty `[workspace]` table to prevent parent workspace collisions under `.koval_tmp/`, share a common `CARGO_TARGET_DIR` (`.shared_target`), unify Forge detection via `probe_forge()`, enforce `-F unsafe-code` at the compiler level, and automatically clean up losing candidate directories after each generation.
- **Deadlock-free profiling with timeouts (`profiler.rs`):** Replaced direct pipe writes with redirected temporary input files (`Stdio::from(File)`), concurrent stdout/stderr reader threads, and a PID-based watchdog enforcing `timeout_ms` across GNU `time`, `perf stat`, `blood profile`, and the async PowerShell Windows RSS fallback.
- **Zero-polling watchdog, shrinker edge cases, weight renormalization & Gate 2 scaling (`oracle.rs`):** Replaced the 2 ms polling loop in `run_binary_once` with direct `child.wait()` + `Condvar` watchdog (~0 µs overhead), added optional Linux `prlimit`/`bwrap` sandboxing, fixed `find_and_shrink_mismatch` for truncated/extra/corrupt frame outputs, renormalized `compute_score_delta` when optional metrics (e.g. `peak_rss_kb == 0`) are unavailable, and added `bench_scale` for scaled Gate 2 streams.
- **Hardened MCP server (`mcp.rs`):** Added mandatory `validate_candidate` checks before compilation, in-memory `BaselineOracle` caching keyed by `(baseline_path, sha256)`, unique per-call temporary directories with cleanup, and strict JSON-RPC 2.0 notification handling (no response when `id` is absent).
- **Beam search, repair identity guard & cancellation (`loop_engine.rs`, `contract.rs`, `ai_client.rs`, `memory.rs`):** Injected diverse top-2 beam parents with `patience = 2`, enforced exact `(id, language, backend)` preservation during repair turns, added cooperative `cancel_flag`, moved Gemini auth to `x-goog-api-key`, added HTTP timeouts + `429`/`503` exponential backoff + token tracking + balanced-brace JSON extraction, expanded banned ambient I/O tokens, and added SQLite `busy_timeout`, indexes, and rule deduplication.
- **CI & UI (`evolve.yml`, `koval-ui`):** Fixed `dry_run` boolean evaluation in `workflow_dispatch`; switched `koval-ui` to event-driven repaints, cached champion code, added a **STOP** button, generation selector, and hardware counter display (`IPC`, `cache_misses`, `blood_profile`).

## v1.0.1
- **Self-healing compiler & Gate 1 repair loop (`loop_engine.rs`, `ai_client.rs`):** Candidates failing compilation or Gate 1 now receive up to `max_repair_attempts` (default `2`) targeted repair turns with exact compiler `stderr` or `shrunk_counterexample_hex` before being committed to `dead_ends`.
- **Full SQLite persistence in MCP server (`mcp.rs`):** `koval_evaluate_candidate` now persists `runs`, `candidates`, `verified_rules`, and `dead_ends` directly into `koval_memory.db`. Added `koval_record_rule` and `koval_run_evolve` MCP tools.
- **Blood profiler & `@budget` feedback (`profiler.rs`, `compiler.rs`):** Captures `blood profile` output and `@budget` diagnostics and injects them into the hardware profiler digest fed to subsequent generations.
- **Cross-platform RSS telemetry (`profiler.rs`):** Added safe (`#![forbid(unsafe_code)]`) Windows Peak Working Set measurement fallback via PowerShell `.PeakWorkingSet64` alongside Linux `/usr/bin/time -v` and `perf stat`.
- **Live streaming progress & champion export in `koval-ui`:** Streams `ProgressEvent`s per candidate/generation in real time and adds an **EXPORT CHAMPION** action to save the winning kernel source to disk.
- **End-to-end integration test (`crates/koval-core/tests/e2e_pipeline.rs`):** Compiles `rust_baseline`, executes the full evolution pipeline, asserts bit-exact Gate 1 pass + SQLite persistence, and verifies counterexample shrinking on a deliberately mutated binary.

## v1.0.0
- Initial full architecture: parallel compile/Gate 1, sequential Gate 2 benchmarking, beam search, multi-provider LLM client, MCP stdio server, `egui` UI styled after `blood-lang.org`, Codespaces, GitHub Actions, and Kaggle runner.
