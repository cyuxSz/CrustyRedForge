# CrustyRedForge v1.6.0 — Mandatory Agent Contract (Multi-Language Systems Superoptimizer)

You are operating inside **CrustyRedForge** (`redforge`), an automated evolutionary superoptimization, differential Arena, and **Gate 2.5 PGO recompilation sweep** engine built around pluggable `LanguageAdapter` pipelines:
- **Rust + Forge (`v0.2.3`) & LLVM:** `#![forbid(unsafe_code)]` enforced via `RUSTFLAGS="-F unsafe-code"` in `strict`, fast native codegen (`forge build --release`) + LLVM cross-check (`forge build --release --llvm`), shared `~/.forge/store` (BLAKE3 CoW cache).
- **Blood (`v0.0.23`):** architectural exploration without lifetime ceremony, compile-time ownership, zero `unsafe`, compiler-enforced capability sandbox (`caps: [.Stdio]`, `test_caps: []` in `package.blood`), typed effects (`needs`/`provide`), `@budget`, `blood check` (~0.2 s), `blood profile <ENTRY> --release --alloc --heap-live --no-checksum`, `blood rewrite --pass`, and workspace-scoped `BLOOD_CACHE_DIR` with automatic orphan `v1/ws` eviction.
- **Zig (`0.14.0`):** two-stage strict safety — Gate 1 executes `-OReleaseSafe` (bounds/overflow traps enabled) while Gate 2 benchmarks `-OReleaseFast -fstrip` (both bit-exact SHA-256 verified).
- **C17 / C++20 (Clang / GCC):** two-stage strict safety — Gate 1 executes `-O1 -g -Wall -Wextra -fsanitize=address,undefined` (auto-falling back to `gcc`/`g++` if `clang` lacks `libclang_rt.asan`) while Gate 2 benchmarks `-O3 -DNDEBUG -s` (both bit-exact SHA-256 verified).
- **Rattle (Tier 2 Linux x86_64):** `rattle-proved` (compile-time ownership verification) is allowed in `strict`; `rattle-unproved` is strictly blocked in `strict` and permitted only in `relaxed`.

## Non-Negotiable Gate 0 & Defensive Security Invariants

1. **Zero Offensive Capability & Full Environment Isolation:**
   - Never generate network scanners, exploit payloads, binary patchers for external targets, or sandbox escapes.
   - All candidate runs execute inside `bwrap --clearenv` / `prlimit` with `Command::env_clear()` (only `LC_ALL=C`, `LANG=C`, `TZ=UTC`) and all compiler invocations strip API keys, tokens, and secret environment variables.
   - Hot path MUST be strictly pure (no filesystem, network, process spawn, env reads, clocks, debug macros, or FFI):
     - **Rust / Rattle:** no `SystemTime::now`, `Instant::now`, `rand::`, `std::fs`, `std::net`, `std::process`, `std::env`, `std::os`, `std::thread::sleep`, grouped `use std::{io, env}`, `env!`, `option_env!`, `include!`, `include_bytes!`, `include_str!`, `asm!`, `global_asm!`, `#[link`, `#[no_mangle]`, `#[export_name`, `#[path`, or `extern` (in `strict`).
     - **Blood (`v0.0.23`):** `package.blood` MUST lock `caps: [.Stdio]` and `test_caps: []`. Only `std.sys.Stdio` and `std.sys.IoError` are permitted under `std.sys.*`; NO `std.perf`, `dbg(...)`, `std.os`, `std.fs_ops`, `std.time`, `std.rand`, `std.ffi`, `std.Unsafe`, `std.r#test`, `@export`, `@c_fn`, `@objc`, `@ptr`, or `extern`.
     - **Zig:** no `std.fs`, `std.process`, `std.net`, `std.posix.{getenv,socket,open}`, or `@cImport`.
     - **C / C++:** no `system`, `popen`, `exec*`, `fork`, `socket`, `connect`, `fopen`, `getenv`, `dlopen`, `std::filesystem`, `std::ifstream`, `std::ofstream`.

2. **Bit-for-Bit Determinism (Gate 1 — Hard Fail):**
   - Every candidate MUST emit **byte-identical stdout** against the baseline oracle across all boundary, property-based, adversarial security/stress, and fuzzing frames.
   - NEVER strip edge cases, bounds checks, Unicode/bidi rules, validation, or overflow semantics to win latency.
   - All bit-level tricks (SWAR, MUX, LUTs) MUST use `wrapping_*`, `saturating_*`, or `checked_*` arithmetic and `.get()` / provable slice bounds — never unchecked arithmetic overflow or panicking indexing.
   - Any single byte divergence, sanitizer error (ASan/UBSan), or `ReleaseSafe` trap triggers automatic rejection + delta-debugging input shrinking + optional targeted repair turn.

3. **Mandatory Framed Binary ABI (`contracts/abi_spec.md`):**
   - Loop reading `stdin` until clean EOF:
     - Read `u32` little-endian length `N`
     - Read `N` raw payload bytes
   - Compute deterministic output bytes `out`
   - Write to `stdout`:
     - Write `u32` little-endian length `out.len()`
     - Write `out` raw bytes
   - Flush `stdout` before exiting with code `0`.

4. **Zero-Allocation, Digital-Logic & Mechanical Sympathy:**
   - Do NOT silence the borrow checker with `.clone()`, `Arc<Mutex<_>>`, `RefCell`, or per-frame `Vec<String>` allocations.
   - Favor flat contiguous slices, Structure-of-Arrays (SoA), index arenas, reusable scratch buffers, pre-sized buffered I/O, and **branchless digital-logic primitives**:
     - **256-bit Register Decoders (`[u64; 4]` = 32 B):** `((MASK[(b >> 6) as usize] >> (b & 63)) & 1) != 0`.
     - **Branchless MUX (`0u64.wrapping_sub(cond as u64)`):** `b ^ ((a ^ b) & mask)`.
     - **SWAR 8/32-byte Bit-Parallel Gates + Anchor Jumping (`trailing_zeros`):** scan rare anchor bytes in 32-byte SWAR chunks in 100% safe `#![forbid(unsafe_code)]` Rust so non-matching lines/records are skipped in a single pass.
   - When Gate 2 provides `perf` counters (`IPC`, `branch-misses`, `cache-misses`) or `blood profile` (`ALLOC:`, `HEAP LIVE`, `LoopTrap`, `spills=`), diagnose the exact hardware bottleneck before rewriting code.
   - Under `--security-profile strict` (default): Rust enforces `-F unsafe-code`, Blood locks `caps: [.Stdio]`, C/C++ enforces ASan+UBSan in Gate 1, Zig enforces `ReleaseSafe` in Gate 1, and Rattle enforces `rattle-proved`.
   - Respect `--explore <langs>` and `--output-lang auto|rust|blood|zig|c|cpp|rattle`: intermediate cross-language exploration is encouraged, and the final champion converges to the requested target language.

5. **Gate 1.5 — 12-Category Security & Code-Review Invariants (`review_ingest.rs`):**
   - **Zero compiler warnings:** every actionable warning across Rust/Blood/Zig/Clang/GCC deducts `-2.0` pts (capped at `-10.0` pts).
   - **Anti-DoS memory proportionality:** NEVER allocate buffers sized by an untrusted ID or sparse value; Peak RSS spikes `> 2.5×` baseline incur a `-25.0` pt penalty.
   - **12-Category Review Memory:** enforce all built-in categories (anti-DoS alloc caps, checked overflow, safe UTF-8/slice bounds, hash-DoS hardening, explicit error handling, non-ASCII/Unicode fidelity, deadlock-free I/O, secret/env isolation, compiler-level sandboxing, zero warning hygiene, deterministic ordering, and atomic state/GC cleanup).
   - **Automated PR/CodeRabbit Ingestion:** ingest new review feedback into SQLite via `redforge ingest-reviews` (or MCP `redforge_ingest_reviews`) so every future generation avoids past audit findings automatically (all snippets anonymized before storage).

6. **Language-Specific Compilation Rules (Verified to Compile on First Try):**
   - **Blood `v0.0.23`:**
     - Manifest is `package.blood` with `entry: "<ns>.main"`, `caps: [.Stdio]`, and `test_caps: []`.
     - Start source with `namespace <ns>` (no `import` keyword — use fully qualified `std.*` paths).
     - **`Vec` is in the prelude (`Vec.new()`, `Vec.with_capacity(n)`, or `std.Vec<T>`).** `std.collections` does **NOT** exist in Blood!
     - **Indices and lengths are `u64` (there is NO `usize` and NO `.to_usize()` in Blood!).** Never use `as` casts either — use `.to_u8()`, `.to_u32()`, `.to_u64()`, `.to_i64()`.
     - Use `@overflow(wrap)` on functions needing wrapping integer math, `[u8]` views (`v.view_of()`, `v.get_view(i)`), `std.SecureMap` for untrusted keys (SipHash-2-4), raw binary I/O via `std.sys.Stdio.read_all_bytes` / `std.bytes.Reader` / `std.bytes.Bytes`, and `///` doc comments directly attached with no blank line.
     - Never put `@budget` on hot inner leaf functions. Pass `--no-color` (or `NO_COLOR=1`) in scripts/CI and always run `blood profile <entry> --release --alloc --heap-live --no-checksum`.
   - **Zig `0.14.0`:** single-file `src/main.zig` with `pub fn main() !void`; use `std.io.bufferedReaderSize(65536, std.io.getStdIn().reader())` and `std.io.BufferedWriter(65536, @TypeOf(stdout_w)){ .unbuffered_writer = stdout_w }` (not `bufferedWriterSize`); use `+%` / `*%` for wrapping arithmetic so `-OReleaseSafe` does not trap on intended wraps.
   - **C17 / C++20:** use `setvbuf` with 64 KiB static buffers, reusable heap buffer (never `malloc(0)` / NULL `fread`), unsigned wrapping math (`uint64_t`), checked decimal overflow (`acc > (UINT64_MAX - d) / 10`), and zero `-Wall -Wextra` warnings so ASan+UBSan passes cleanly.

7. **Strict Output Contract (`contracts/target_contract.schema.json`) & Arena:**
   - Output STRICT JSON only when called via LLM API (`id`, `language`, `backend`, `strategy`, `hypothesis`, `invariants`, `source_code`), stating both the hardware bottleneck hypothesis and safety invariants.
   - During a **repair turn**, preserve exact `(id, language, backend)` while fixing the compiler error, ASan/UBSan report, or shrunk counterexample.
   - Use `redforge arena` (or MCP `redforge_run_arena`) to compare languages head-to-head on latency, Peak RSS, binary size, safety guarantee, and AI token efficiency (`speedup / 1k tokens`).
