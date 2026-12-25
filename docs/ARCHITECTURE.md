# CrustyRedForge v1.4.0 Architecture

```text
                ┌──────────────────────────────────────────────────────┐
                │  Baseline Kernel (.rs/.blood/.zig/.c/.cpp/.rtl)      │
                └──────────────────────────┬───────────────────────────┘
                                           ▼
                ┌──────────────────────────────────────────────────────┐
                │  Deterministic + Adversarial Corpus                  │
                │  (standard | security | stress + --corpus-dir)       │
                └──────────────────────────┬───────────────────────────┘
                                           ▼
                ┌──────────────────────────────────────────────────────┐
                │  Immutable Oracle (SHA-256 + Cached Gate 1/2 Wires   │
                │  & Shared TempInputFile + Per-Adapter RunPolicy)     │
                └──────────────┬────────────────────────┬──────────────┘
                               ▼                        ▼
        ┌──────────────────────────────────┐   ┌───────────────────────────────────┐
        │   Evolution Loop (evolve)        │   │   Differential Arena (arena)      │
        │   Beam Search P1..Pn (Gen 1..G)  │   │   Head-to-Head Multi-Language     │
        └──────────────┬───────────────────┘   └────────────────┬──────────────────┘
                       └──────────────────┬─────────────────────┘
                                          ▼
        ┌──────────────────────────────────────────────────────────────────────┐
        │  Pluggable LanguageAdapter Registry (`adapters.rs`)                  │
        │  - RustAdapter   : Forge native / LLVM (`-F unsafe-code` in strict)  │
        │  - BloodAdapter  : `blood check` + `--release --lto=thin` + `@budget`│
        │  - ZigAdapter    : 2-stage `-OReleaseSafe` (G1) -> `-OReleaseFast`   │
        │  - C/CppAdapter  : 2-stage ASan+UBSan (G1) -> `-O3 -DNDEBUG -s` (G2) │
        │  - RattleAdapter : `rattle-proved` (strict) vs `unproved` (relaxed)  │
        └─────────────────────────────────┬────────────────────────────────────┘
                                          ▼
        ┌──────────────────────────────────────────────────────────────────────┐
        │  Gate 1 (Parallel) + Gate 1.5 + Self-Healing + Gate 2 (Sequential)   │
        │  - Lexer-aware 256-bit [u64;4] + 8B SWAR security scanner            │
        │  - 32B SWAR anchor-jumping warning counter (7.16× dogfooded)         │
        │  - Zero-polling Condvar watchdog + per-adapter bwrap/prlimit policy  │
        │  - Isolated RunTokenTracker (per-run, per-language, repair tokens)   │
        │  - Gate 2 isolated median/p95/jitter%, Peak RSS anti-DoS, perf stat  │
        │  - Rolling 2-gen GC (`--keep-gens 2`) + target-scoped SQLite memory  │
        └──────────────────────────────────────────────────────────────────────┘
```

## Key Crates
- `crates/redforge-core`: Zero-unsafe library (`adapters`, `arena`, `contract`, `corpus`, `compiler`, `profiler`, `oracle`, `memory`, `ai_client`, `loop_engine`, `mcp`) + 32 unit & E2E integration tests.
- `crates/redforge-cli`: Headless binary (`doctor`, `evolve`, `arena`, `evaluate`, `clean`, `memory`, `mcp`) with `--explore` multi-language selection, rolling build GC, tokenomics reporting, and cooperative `Ctrl+C` partial-champion export.
- `crates/redforge-ui`: Native GPU window (`egui`/`eframe`, Bayer-dithered liquid-blood theme) with 6-toolchain badges (`CARGO`, `FORGE`, `BLOOD`, `ZIG`, `C/C++`, `RATTLE`), `CORPUS`, `OUT`, `SEC`, `CLEAN`, cooperative `STOP`, Gate 1.5 alerts, and per-run token stats.
