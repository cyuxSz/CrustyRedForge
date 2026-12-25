# CrustyRedForge v1.6.0 Architecture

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
                │  & Shared TempInputFile + Isolated Env RunPolicy)    │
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
        │  - BloodAdapter  : v0.0.23 `caps: [.Stdio]` + `blood check/profile`  │
        │  - ZigAdapter    : 2-stage `-OReleaseSafe` (G1) -> `-OReleaseFast`   │
        │  - C/CppAdapter  : 2-stage ASan+UBSan (G1) -> `-O3 -DNDEBUG -s` (G2) │
        │  - RattleAdapter : `rattle-proved` (strict) vs `unproved` (relaxed)  │
        └─────────────────────────────────┬────────────────────────────────────┘
                                          ▼
        ┌──────────────────────────────────────────────────────────────────────┐
        │  Gate 1 (Parallel) + Gate 1.5 + Self-Healing + Gate 2 (Sequential)   │
        │  - Lexer-aware 256-bit [u64;4] + 8B SWAR scanner + Blood `caps` lock │
        │  - `env_clear()` + `bwrap --clearenv` + stripped compiler secret env │
        │  - 12-category CodeRabbit/PR review ingestion (`review_ingest.rs`)   │
        │  - 32B SWAR anchor-jumping warning counter (7.16× dogfooded)         │
        │  - Zero-polling Condvar watchdog + real `blood profile --alloc`      │
        │  - Isolated RunTokenTracker (per-run, per-language, repair tokens)   │
        │  - Rolling 2-gen GC + Blood v1/ws origin GC + SQLite knowledge base  │
        └──────────────────────────────────────────────────────────────────────┘
```

## Key Crates
- `crates/redforge-core`: Zero-unsafe library (`adapters`, `arena`, `contract`, `corpus`, `compiler`, `gate25`, `profiler`, `oracle`, `memory`, `review_ingest`, `ai_client`, `loop_engine`, `mcp`) + 39 unit & E2E integration tests.
- `crates/redforge-cli`: Headless binary (`doctor`, `evolve`, `arena`, `sweep`, `evaluate`, `ingest-reviews`, `clean`, `memory`, `mcp`) with Gate 2.5 PGO sweeps, `--explore` multi-language selection, rolling build & Blood `v1/ws` GC, tokenomics reporting, and cooperative `Ctrl+C` partial-champion export.
- `crates/redforge-ui`: Native GPU window (`egui`/`eframe`, Bayer-dithered liquid-blood theme) with 6-toolchain badges (`CARGO`, `FORGE`, `BLOOD`, `ZIG`, `C/C++`, `RATTLE`), `CORPUS`, `OUT`, `SEC`, `CLEAN`, cooperative `STOP`, Gate 1.5 alerts, and per-run token stats.
