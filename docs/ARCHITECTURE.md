# REDFORGE v1.0.1 Architecture

```text
                ┌──────────────────────────────────────┐
                │  Baseline Kernel (.rs or .blood)     │
                └──────────────────┬───────────────────┘
                                   ▼
                ┌──────────────────────────────────────┐
                │  Deterministic Corpus + Fuzzing      │
                │  (Boundary + Property + Binary Fuzz) │
                └──────────────────┬───────────────────┘
                                   ▼
                ┌──────────────────────────────────────┐
                │  Immutable Oracle (SHA-256 + Base)   │
                └──────────────────┬───────────────────┘
                                   ▼
   ┌───────────────────► Beam Search Cycle (Gen 1..G) ◄──────────────────┐
   │                               │                                     │
   │  1. Query SQLite Memory       │  2. AI / MCP / Dry-Run generates    │
   │     (verified_rules +         │     P1..Pn (Rust Forge, Rust LLVM,  │
   │      dead_ends)               │     Blood v0.0.22)                  │
   │                               ▼                                     │
   │  3. Parallel Compile + Gate 1 Bit-Exact + Self-Healing Repair Loop  │
   │     - Timeout guard (kills hangs/infinite loops)                    │
   │     - Delta-debugging shrinker on first diverging frame             │
   │     - Up to K targeted repair turns with stderr / shrunk hex        │
   │                               ▼                                     │
   │  4. Sequential Isolated Gate 2 Telemetry                            │
   │     - Median/p95/stddev ms, Peak RSS (Linux & Windows fallback)     │
   │     - Linux `perf stat` (instructions, cycles, IPC, cache-misses)   │
   │     - Blood `blood profile` + `@budget` diagnostics                 │
   │     - Optional GPU stderr markers (`gpu_ms`, `vram_kb`)             │
   │     - Binary size (`strip` + `forge size`)                          │
   │                               ▼                                     │
   │  5. Weighted Score (+50 / +10) & Top-K Beam Selection ──────────────┘
   │                               │
   └────────────────── Persist Verified Rules & Dead Ends (SQLite) ──────┘
```

## Key Crates
- `crates/redforge-core`: Zero-unsafe library (`contract`, `corpus`, `compiler`, `profiler`, `oracle`, `memory`, `ai_client`, `loop_engine`, `mcp`) + unit & E2E integration tests.
- `crates/redforge-cli`: Headless binary (`doctor`, `evolve`, `evaluate`, `memory`, `mcp`) for Kaggle, GitHub Actions, Codespaces, and Antigravity.
- `crates/redforge-ui`: Native GPU window (`egui`/`eframe`, obsidian/crimson theme modeled on `blood-lang.org`) with live event streaming and champion export.
