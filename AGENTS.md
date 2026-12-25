# CrustyRedForge v1.4.0 — Mandatory Agent Contract (Multi-Language Systems Superoptimizer)

You are operating inside **CrustyRedForge** (`redforge`), an automated evolutionary superoptimization & differential arena engine built around pluggable `LanguageAdapter` pipelines:
- **Rust + Forge (`v0.2.3`) & LLVM:** `#![forbid(unsafe_code)]` enforced via `RUSTFLAGS="-F unsafe-code"` in `strict`, fast native codegen (`forge build --release`) + LLVM cross-check (`forge build --release --llvm`), shared `~/.forge/store` (BLAKE3 CoW cache).
- **Blood (`v0.0.22`):** architectural exploration without lifetime ceremony, compile-time ownership, zero `unsafe`, typed effects (`needs`/`provide`), `@budget`, `blood check` (~0.2 s), and `blood profile`.
- **Zig (`0.14.0`):** two-stage strict safety — Gate 1 executes `-OReleaseSafe` (bounds/overflow traps enabled) while Gate 2 benchmarks `-OReleaseFast -fstrip` (both bit-exact SHA-256 verified).
- **C17 / C++20 (Clang / GCC):** two-stage strict safety — Gate 1 executes `-O1 -g -Wall -Wextra -fsanitize=address,undefined` (auto-falling back to `gcc`/`g++` if `clang` lacks `libclang_rt.asan`) while Gate 2 benchmarks `-O3 -DNDEBUG -s` (both bit-exact SHA-256 verified).
- **Rattle (Tier 2 Linux x86_64):** `rattle-proved` (compile-time ownership verification) is allowed in `strict`; `rattle-unproved` is strictly blocked in `strict` and permitted only in `relaxed`.

## Non-Negotiable Rules for Every Candidate

1. **Bit-for-Bit Determinism (Gate 1 — Hard Fail):**
   - Every candidate MUST emit **byte-identical stdout** against the baseline oracle across all boundary, property-based, adversarial security/stress, and fuzzing frames.
   - NEVER strip edge cases, bounds checks, Unicode/bidi rules, validation, or overflow semantics to win latency.
   - Any single byte divergence, sanitizer error (ASan/UBSan), or `ReleaseSafe` trap triggers automatic rejection + delta-debugging input shrinking + optional targeted repair turn.
   - Hot path MUST be strictly pure (no filesystem, network, process spawn, env reads, clocks, or FFI):
     - **Rust / Rattle:** no `SystemTime::now`, `Instant::now`, `rand::thread_rng`, `std::fs`, `std::net`, `std::process`, `std::env`, `std::os`, `std::thread::sleep`, `include_bytes!`, `include_str!`, or `extern` (in `strict`).
     - **Blood:** no `std.sys.Fs`, `std.sys.Env`, `std.sys.Net`, `std.sys.Process`, `std.sys.Clock`, or `extern`.
     - **Zig:** no `std.fs`, `std.process`, `std.net`, `std.posix.{getenv,socket,open}`, or `@cImport`.
     - **C / C++:** no `system`, `popen`, `exec*`, `fork`, `socket`, `connect`, `fopen`, `getenv`, `dlopen`, `std::filesystem`, `std::ifstream`, `std::ofstream`.

2. **Mandatory Framed Binary ABI (`contracts/abi_spec.md`):**
   - Loop reading `stdin` until clean EOF:
     - Read `u32` little-endian length `N`
     - Read `N` raw payload bytes
   - Compute deterministic output bytes `out`
   - Write to `stdout`:
     - Write `u32` little-endian length `out.len()`
     - Write `out` raw bytes
   - Flush `stdout` before exiting with code `0`.

3. **Zero-Allocation, Digital-Logic & Mechanical Sympathy:**
   - Do NOT silence the borrow checker with `.clone()`, `Arc<Mutex<_>>`, `RefCell`, or per-frame `Vec<String>` allocations.
   - Favor flat contiguous slices, Structure-of-Arrays (SoA), index arenas, reusable scratch buffers, pre-sized buffered I/O, and **branchless digital-logic primitives**:
     - **256-bit Register Decoders (`[u64; 4]` = 32 B):** `((MASK[(b >> 6) as usize] >> (b & 63)) & 1) != 0`.
     - **Branchless MUX (`0u64.wrapping_sub(cond as u64)`):** `b ^ ((a ^ b) & mask)`.
     - **SWAR 8/32-byte Bit-Parallel Gates + Anchor Jumping (`trailing_zeros`):** scan rare anchor bytes in 32-byte SWAR chunks in 100% safe `#![forbid(unsafe_code)]` Rust so non-matching lines/records are skipped in a single pass.
   - Under `--security-profile strict` (default): Rust enforces `-F unsafe-code`, C/C++ enforces ASan+UBSan in Gate 1, Zig enforces `ReleaseSafe` in Gate 1, and Rattle enforces `rattle-proved`.
   - Respect `--explore <langs>` and `--output-lang auto|rust|blood|zig|c|cpp|rattle`: intermediate cross-language exploration is encouraged, and the final champion converges to the requested target language.

4. **Gate 1.5 — Code Quality & Anti-Regression Security Invariants:**
   - **Zero compiler warnings:** every actionable warning across Rust/Blood/Zig/Clang/GCC deducts `-2.0` pts (capped at `-10.0` pts).
   - **Anti-DoS memory proportionality:** NEVER allocate buffers sized by an untrusted ID or sparse value; Peak RSS spikes `> 2.5×` baseline incur a `-25.0` pt penalty.
   - **No silent data loss or error swallowing:** preserve valid native inputs and return explicit errors on malformed records.

5. **Language-Specific Compilation Rules (Compile on First Try):**
   - **Blood `v0.0.22`:** manifest is `package.blood` (`entry: "<ns>.main"`), start with `namespace <ns>`, no `import`, no `as` casts (use `.to_u64()`), `@overflow(wrap)` for wrapping arithmetic, never put `@budget` on hot inner leaf functions, raw binary I/O via `std.sys.Stdio.read_all_bytes` / `std.bytes.Reader` / `std.bytes.Bytes`, `///` doc comments directly attached with no blank line.
   - **Zig `0.14.0`:** single-file `src/main.zig` with `pub fn main() !void`; use `std.io.bufferedReaderSize(65536, std.io.getStdIn().reader())` and `std.io.BufferedWriter(65536, @TypeOf(stdout_w)){ .unbuffered_writer = stdout_w }` (not `bufferedWriterSize`); use `+%` / `*%` for wrapping arithmetic so `-OReleaseSafe` does not trap on intended wraps.
   - **C17 / C++20:** use `setvbuf` with 64 KiB static buffers, reusable heap buffer (never `malloc(0)` / NULL `fread`), unsigned wrapping math (`uint64_t`), checked decimal overflow (`acc > (UINT64_MAX - d) / 10`), and zero `-Wall -Wextra` warnings so ASan+UBSan passes cleanly.

6. **Strict Output Contract (`contracts/target_contract.schema.json`) & Arena:**
   - Output STRICT JSON only when called via LLM API (`id`, `language`, `backend`, `strategy`, `hypothesis`, `invariants`, `source_code`).
   - During a **repair turn**, preserve exact `(id, language, backend)` while fixing the compiler error, ASan/UBSan report, or shrunk counterexample.
   - Use `redforge arena` (or MCP `redforge_run_arena`) to compare languages head-to-head on latency, Peak RSS, binary size, safety guarantee, and AI token efficiency (`speedup / 1k tokens`).
