# CrustyRedForge Architecture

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

The dependencies only point down: the core knows nothing about models, databases or windows.

```text
redforge-ui ──► redforge-evolve ──► redforge-core
redforge-cli ─► redforge-evolve (feature `ai`), redforge-lang-js (feature `js`), redforge-core
redforge-evolve ─► redforge-lang-js (feature `js`, for the MCP tool)
redforge-lang-js ─► redforge-core
```

- `crates/redforge-core`: everything that verifies and measures, without network, database or model: `adapters`, `arena`, `compiler`, `contract`, `corpus`, `duel` (paired timing and margins of error), `gate25`, `go`, `installer` (official sources, checked by SHA-256), `oracle`, `profiler`, `proposer` (the interface a model has to fulfil), `sandbox`, `source_guard`, `supervisor`.
- `crates/redforge-evolve`: the optional AI module: `ai_client`, `loop_engine`, `memory` (SQLite), `review_ingest`, `mcp`.
- `crates/redforge-lang-js`: the experimental JavaScript module.
- `crates/redforge-cli`: the `redforge` binary. Without the `ai` and `js` features it still runs `doctor`, `modules`, `setup`, `arena`, `evaluate`, `sweep` and `clean`.
- `crates/redforge-ui`: the `egui` window, with the cycle, the arena and its margins of error, the memory, the champion's code and the state of the compilers.

## What a Candidate Can Reach

On Linux with `bwrap`, a run starts from an empty root. Only these are mounted, read-only: the system libraries and tools, the program itself, its input file when it has one, and what a profiler declares (`/sys` for `perf`). There is no network, no home folder, no project and no `/etc` beyond the loader cache. `prlimit` caps memory, processor time and file size.

`blood profile` compiles and runs the candidate, so it works on a private copy of the package with its own cache, the only folder it can write to, deleted afterwards.

Without `bwrap` the run keeps the empty environment and the limits, and the program says that the isolation is weaker.
