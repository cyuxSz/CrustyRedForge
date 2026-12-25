# Blood v0.0.23 + Forge v0.2.3 Integration Reference

## Blood (`anomalyco/blood` v0.0.23)
- Install (Linux/macOS):
  ```bash
  curl -fsSLO https://github.com/anomalyco/blood/raw/v0.0.23/tools/install/install.sh
  sh install.sh --version 0.0.23
  ```
- Key commands and features used by CrustyRedForge `v1.5.0`:
  - `package.blood` capability lock: every candidate package declares `caps: [.Stdio]` and `test_caps: []` so the Blood compiler itself rejects `.Fs`, `.Net`, `.Process`, `.Env`, `.Clock`, `.Random`, `.Db`, `std.sys.Host`, and FFI/unsafe escapes at Gate 0.
  - `BLOOD_CACHE_DIR=<workspace>/.blood_cache` + `BLOOD_CACHE_MAX_GB=2`: isolates Blood `v0.0.23`'s new workspace store (`v1/ws/<key>/f36/`) inside the working directory instead of leaking ephemeral candidate builds into `$HOME/.cache/blood/v1/ws/`. `gc_stale_workspace_artifacts` reads `v1/ws/<key>/origin` (`physical_path`) to evict orphaned candidate stores automatically.
  - `blood --no-color check` — ~0.2 s incremental type/ownership/effect/capability verification (Gate 0).
  - `blood --no-color build --release --lto=thin` — native release binary (`NO_COLOR=1` for clean parser diagnostics).
  - `blood --no-color profile <ENTRY> --release --alloc --heap-live --no-checksum --runs 1 --warmup 0` — real runtime + static analyzer reporting `run (med)`, `ALLOC:` counts/bytes/buffer copies, `HEAP LIVE` peak, `LoopTrap` hints, and `spills=`/`traps=` (parsed directly by `profiler.rs`; failures are surfaced explicitly, never hidden).
  - `blood rewrite --pass <pass>` — built-in AST codemod tool (`namespace-semicolon`, `explicit-visibility`, `bare-match-variant`, `callable-type`, `attribute-syntax`).
  - `blood guide {overview,std,effects,perf,traps,ffi,packages,language}` — built-in language reference.
- Critical `v0.0.23` syntax facts (avoid common LLM hallucinations):
  - `Vec` is in the prelude (`std.Vec<T>`). **`std.collections` does not exist.**
  - Indices and lengths are `u64`. **`usize` and `.to_usize()` do not exist** (use `.to_u8()`, `.to_u32()`, `.to_u64()`, `.to_i64()` — never `as`).
  - Use `std.SecureMap` (SipHash-2-4) for untrusted keys when preventing hash-flooding DoS.

## Forge (`0xtlt/forge` v0.2.3)
- Install (Linux/macOS):
  ```bash
  curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
  ```
- Key commands used by CrustyRedForge:
  - `forge build --release` — native Rust backend (0 MB `libLLVM`), uses `~/.forge/store` BLAKE3 CoW cache.
  - `forge build --release --llvm` — cross-check same Rust code on LLVM backend.
  - `forge size` — binary section size inspection.
  - Env: `FORGE_STORE_INCREMENTAL=1`, with all host secret/API-key env vars stripped before spawning.
