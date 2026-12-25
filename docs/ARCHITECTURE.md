# CrustyRedForge v1.1.0 Architecture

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
   │     (deduped verified_rules   │     P1..Pn (Rust Forge, Rust LLVM,  │
   │      + deduped dead_ends)     │     Blood v0.0.22)                  │
   │                               ▼                                     │
   │  3. Parallel Contract + Compile + Gate 1 + Self-Healing Repair      │
   │     - Single-pass lexer-aware [u16; 256] security scanner           │
   │     - Timeout watchdog (zero-polling child.wait + Condvar)          │
   │     - Zero-copy decode_frame_slices + delta-debugging shrinker      │
   │     - Up to K targeted repair turns preserving (id, lang, backend)  │
   │                               ▼                                     │
   │  4. Sequential Isolated Gate 2 Telemetry (shared TempInputFile)     │
   │     - Median/p95/stddev ms, Peak RSS (Linux & Windows fallback)     │
   │     - Linux `perf stat` (instructions, cycles, IPC, cache-misses)   │
   │     - Blood `blood profile` + `@budget` diagnostics                 │
   │     - Optional GPU stderr markers (`gpu_ms`, `vram_kb`)             │
   │     - Binary size (`strip` + `forge size`, balanced cross-lang cap) │
   │                               ▼                                     │
   │  5. Weighted Score (+50 / +10), Top-K Beam + best_for_output_lang ──┘
   │     (--persistent, --security-profile, --output-lang, Ctrl+C stop)  │
   └────────────────── Persist Verified Rules & Dead Ends (SQLite) ──────┘
```

## Key Crates
- `crates/redforge-core`: Zero-unsafe library (`contract`, `corpus`, `compiler`, `profiler`, `oracle`, `memory`, `ai_client`, `loop_engine`, `mcp`) + 21 unit & E2E integration tests.
- `crates/redforge-cli`: Headless binary (`doctor`, `evolve`, `evaluate`, `memory`, `mcp`) with cooperative `Ctrl+C` partial-champion export for Kaggle, GitHub Actions, Codespaces, and Antigravity.
- `crates/redforge-ui`: Native GPU window (`egui`/`eframe`, Bayer-dithered liquid-blood theme modeled on `blood-lang.org`) with live event streaming, `Persistent`/`SEC`/`OUT` controls, cooperative `STOP`, and champion export.
