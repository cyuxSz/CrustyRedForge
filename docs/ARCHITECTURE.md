# KOVAL Architecture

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
        │  - BloodAdapter  : v0.0.24 `caps: [.Stdio]` + `blood check/profile`  │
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
koval-ui ──► koval-evolve ──► koval-core
koval-cli ─► koval-evolve (feature `ai`), koval-lang-js (feature `js`), koval-core
koval-evolve ─► koval-lang-js (feature `js`, for the MCP tool)
koval-lang-js ─► koval-core
```

- `crates/koval-core`: everything that verifies and measures, without network, database or model: `adapters`, `arena`, `budget` (marks for CI), `compiler`, `contract`, `corpus`, `duel` (paired timing and margins of error), `gate25`, `go`, `goal` (weights and limits), `hotspots`, `installer` (official sources, checked by SHA-256), `oracle`, `profiler`, `program` (two builds of any program), `proposer` (the interface a model has to fulfil), `sandbox`, `source_guard`, `supervisor`.
- `crates/koval-evolve`: the optional AI module: `ai_client`, `loop_engine`, `memory` (SQLite), `review_ingest`, `mcp`.
- `crates/koval-lang-js`: the experimental JavaScript module.
- `crates/koval-cli`: the `koval` binary. Without the `ai` and `js` features it still runs `doctor`, `modules`, `setup`, `arena`, `evaluate`, `program`, `budget`, `hotspots`, `sweep` and `clean`.
- `crates/koval-ui`: the `egui` window, with the cycle, the arena and its margins of error, the memory, the champion's code and the state of the compilers.

## What a Candidate Can Reach

On Linux with `bwrap`, a run starts from an empty root. Only these are mounted, read-only: the system libraries and tools, the program itself, its input file when it has one, and what a profiler declares (`/sys` for `perf`). There is no network, no home folder, no project and no `/etc` beyond the loader cache. `prlimit` caps memory, processor time and file size.

`blood profile` compiles and runs the candidate, so it works on a private copy of the package with its own cache, the only folder it can write to, deleted afterwards.

The runtime boundary is bubblewrap. Token filters reject known ambient I/O and build-mode checks, including indirect names, unlisted C and C++ headers, Rust macro substitutions and Zig POSIX access. They cannot prove safety. The host still runs the compiler.

The strict policy checks the candidate source before starting a model or batch run. Without working `bwrap`, the CLI requires `--allow-unsandboxed` and MCP requires `allow_unsandboxed: true` for these runs and inline MCP code. Built-in dry runs and direct local files remain available with a warning. An explicit entry cannot receive a model repair without the same check. MCP measurement results carry `sandbox` and `sandbox_warning`.

Compiler and profile merge commands retain their working directory and filtered environment under the supervisor. Their limits are 120 seconds and 1 MiB per stream, plus 4 GiB each for data and file size with Linux `prlimit`. Unix jobs run in separate process groups so the watchdog and CLI can terminate descendants, even after the leader leaves a pipe open. Only inside bubblewrap, a fork probe enables `--nproc=512` if a small limit permits work and a tighter one blocks it. The Windows RSS helper clears both environments.

Runtime repair feedback is reconstructed from the failure class, exit code, first differing byte offset and lengths. Shrunk inputs and bounded untrusted text stay local. Compiler feedback removes paths and sensitive environment values before a 4 KiB cap. Each workspace gets a `.koval-workspace` marker. CLI and MCP cleanup check it before deleting artifacts including `g25_*`, except for legacy `.koval_tmp` and `.koval_*_tmp` directories.
