# CrustyRedForge v1.2.0 — Mandatory Agent Contract (`Rust ⇄ Blood`)

You are operating inside **CrustyRedForge** (`redforge`), an automated evolutionary superoptimization engine bridging:
- **Blood (`v0.0.22`)**: architectural exploration without lifetime ceremony, compile-time ownership, zero `unsafe`, typed effects (`needs`/`provide`), `@budget`, `blood check` (~0.2s incremental), `blood profile --release --alloc --no-checksum` (PMU), and `pkg/verify` (`std.Tape`).
- **Rust + Forge (`v0.2.3`)**: zero-LLVM native codegen (`forge build --release`) + LLVM cross-check (`forge build --release --llvm`), sharing `~/.forge/store` (BLAKE3 CoW cache) and `forge size`.

## Non-Negotiable Rules for Every Candidate

1. **Bit-for-Bit Determinism (Gate 1 — Hard Fail):**
   - Every candidate MUST emit **byte-identical stdout** against the baseline oracle across all boundary, property-based, adversarial security/stress, and fuzzing frames.
   - NEVER strip edge cases, bounds checks, Unicode/bidi rules, validation, or overflow semantics to win latency.
   - Any single byte divergence triggers automatic rejection + delta-debugging input shrinking + optional targeted repair turn.
   - Hot path MUST be strictly pure: no `SystemTime::now`, `Instant::now`, `rand::thread_rng`, `std::fs`, `std::net`, `std::process`, `std::env`, `std::os`, `std::thread::sleep`, `include_bytes!`, `include_str!` in Rust, and no `std.sys.Fs`, `std.sys.Env`, `std.sys.Net`, `std.sys.Process`, `std.sys.Clock`, or `extern` FFI in Blood.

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
     - **256-bit Register Decoders (`[u64; 4]` = 32 B):** `((MASK[(b >> 6) as usize] >> (b & 63)) & 1) != 0` — collapses multi-way `match` chains into 4 CPU registers (zero L1 pressure, zero branch misses).
     - **Branchless MUX (`0u64.wrapping_sub(cond as u64)`):** `b ^ ((a ^ b) & mask)` or `cmov`-friendly conditional arithmetic for unpredictable transitions.
     - **SWAR 8-byte Bit-Parallel Gates + Priority Encoders (`trailing_zeros` / `leading_zeros`):** process 8 ASCII bytes per cycle via `u64::from_ne_bytes` in 100% safe `#![forbid(unsafe_code)]` Rust.
   - Under `--security-profile strict` (default), Rust candidates MUST include `#![forbid(unsafe_code)]` (also enforced via `RUSTFLAGS="-F unsafe-code"`). Only under `--security-profile relaxed` may candidates use bounded `get_unchecked` or `std::arch` SSE2/AVX2 SIMD decoders while still passing 100% bit-exact Gate 1 SHA-256.
   - Respect `--output-lang auto|rust|blood`: intermediate `Rust ⇄ Blood` exploration is encouraged, and the final champion converges to the requested target language.
   - Blood candidates MUST pass `blood check`, declare effects explicitly, and respect `@budget` diagnostics when present.

4. **Gate 1.5 — Code Quality & Anti-Regression Security Invariants:**
   - **Zero compiler warnings:** every Rust/Blood warning deducts `-2.0` pts (capped at `-10.0` pts).
   - **Anti-DoS memory proportionality:** NEVER allocate buffers sized by an untrusted ID or sparse value (`vec![false; max_id + 1]` is an `O(max_id)` memory bomb); Peak RSS spikes `> 2.5x` baseline incur a `-25.0` pt penalty. Keep allocations proportional to actual item count `O(N)`.
   - **No silent data loss or error swallowing:** when hardening validation (paths, filenames, symlinks, encoding), return explicit errors or preserve valid native inputs — never silently skip valid records.
   - **Module integrity:** never delete private helpers still referenced by sibling functions during a refactor.

5. **Blood `v0.0.22` Critical Syntax Rules (Compile on First Try):**
   - **Manifest (`package.blood`, NOT `blood.toml`):** `Package { name: "..." version: "0.1.0" src: "src" entry: "<ns>.main" }`. Every `src/main.blood` MUST start with `namespace <ns>` matching `entry`.
   - **No `import` statements:** use full qualified paths (`std.sys.Stdio`, `std.bytes.Bytes`, `std.bytes.Reader`, `std.collections.Vec`).
   - **No `as` casts:** use explicit conversion methods (`.to_u8()`, `.to_u32()`, `.to_u64()`, `.to_i64()`, `.to_usize()`).
   - **Overflow checks stay ON in `--release`:** annotate wrapping hash/math functions with `@overflow(wrap)` instead of relying on unchecked wrap.
   - **`@budget(max_heap_allocs: 0)` disables inlining:** place `@budget` on test wrappers or entry harnesses, NEVER on inner hot leaf functions.
   - **Avoid accidental clones:** `Vec.get(i)` clones elements; borrow with `v[i]` or `v.get_view(i)`.
   - **Raw binary ABI I/O:** read with `std.sys.Stdio.read_all_bytes(cap)?`, parse with `std.bytes.Reader.new(raw.view_of())` (`u32_le()`, `take(n)` which returns `Option<[u8]>` — pass slices as `[u8]` and index with `v[i]`), build output with `std.bytes.Bytes.with_capacity(n)` (`push_u32_le`, `push_u64_le`), write with `std.sys.Stdio.write_out(out.view_of())?`.
   - **Comments:** use `//` for standalone/file comments; `///` doc comments MUST be directly attached to a declaration with no blank line or `blood check` will reject them.
   - **Entry signature:** `pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError }`.
   - **Static linting (optional):** `bandage` (`anveld-dev/bandage`) can analyze Blood workspaces offline (~0.2s) for dead code, unused deps, and cycles.

6. **Strict Output Contract (`contracts/target_contract.schema.json`):**
   - Output STRICT JSON only (no markdown prose outside the JSON object when called via LLM API).
   - Required fields per candidate: `id` (`P1`, `P2`, ...), `language`, `backend`, `strategy`, `hypothesis`, `invariants`, `source_code`.
   - During a **repair turn**, return a single candidate JSON object with the same `(id, language, backend)` fixing the reported compiler error or shrunk counterexample without dropping invariants.

7. **Target-Scoped Evolutionary Memory Discipline:**
   - Read target-prioritized `verified_rules` and target-scoped `dead_ends` from SQLite before proposing candidates.
   - NEVER repeat a strategy listed in `dead_ends` unless you explicitly fix the shrunk counterexample.
   - Use the hardware profiler digest (`median_ms`, `p95_ms`, `jitter_pct`, `peak_rss_kb`, `page_faults`, `instructions`, `cache_misses`, `branch_misses`, `blood_profile`, `@budget`, `warning_count`, `binary_bytes`) to justify every mutation.
