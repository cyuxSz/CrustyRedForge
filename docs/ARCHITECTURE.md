# CrustyRedForge v1.2.0 Architecture

```text
                ┌──────────────────────────────────────┐
                │  Baseline Kernel (.rs or .blood)     │
                └──────────────────┬───────────────────┘
                                   ▼
                ┌──────────────────────────────────────┐
                │  Deterministic + Adversarial Corpus  │
                │  (standard | security | stress)      │
                └──────────────────┬───────────────────┘
                                   ▼
                ┌──────────────────────────────────────┐
                │  Immutable Oracle (SHA-256 + Cached  │
                │  Wires & Shared TempInputFile)       │
                └──────────────────┬───────────────────┘
                                   ▼
   ┌───────────────────► Beam Search Cycle (Gen 1..G) ◄──────────────────┐
   │                               │                                     │
   │  1. Target-Scoped SQLite      │  2. Adaptive-Temp AI / MCP / DryRun │
   │     (target-first rules +     │     P1..Pn (Blood v0.0.22, Forge,   │
   │      isolated dead_ends)      │     LLVM; digital-logic + SIMD)     │
   │                               ▼                                     │
   │  3. Parallel Contract + Compile + Gate 1 + Self-Healing Repair      │
   │     - 256-bit [u64;4] decoder + 8B SWAR lexer-aware scanner         │
   │     - Actionable compiler warning counter (Gate 1.5)                │
   │     - Timeout watchdog (zero-polling child.wait + Condvar)          │
   │     - Zero-copy decode_frame_slices + delta-debugging shrinker      │
   │     - Up to K targeted repair turns preserving (id, lang, backend)  │
   │                               ▼                                     │
   │  4. Sequential Isolated Gate 2 Telemetry (Cached TempInputFile)     │
   │     - Median/p95/stddev/jitter%, Peak RSS + anti-DoS (>2.5x) guard  │
   │     - Linux `perf stat` (instructions, cycles, IPC, cache-misses)   │
   │     - Blood `blood profile` + `@budget` diagnostics                 │
   │     - Optional GPU stderr markers (`gpu_ms`, `vram_kb`)             │
   │     - Binary size (`strip` + `forge size`, balanced cross-lang cap) │
   │                               ▼                                     │
   │  5. Weighted Score + Gate 1.5, Rolling 2-Gen GC & Target Export ────┘
   │     (--persistent, --security-profile, --output-lang, --keep-gens)  │
   └────────────────── Persist Verified Rules & Dead Ends (SQLite) ──────┘
```

## Key Crates
- `crates/redforge-core`: Zero-unsafe library (`contract`, `corpus`, `compiler`, `profiler`, `oracle`, `memory`, `ai_client`, `loop_engine`, `mcp`) + 27 unit & E2E integration tests.
- `crates/redforge-cli`: Headless binary (`doctor`, `evolve`, `evaluate`, `clean`, `memory`, `mcp`) with rolling build-artifact GC and cooperative `Ctrl+C` partial-champion export.
- `crates/redforge-ui`: Native GPU window (`egui`/`eframe`, Bayer-dithered liquid-blood theme modeled on `blood-lang.org`) with live event streaming, `Persistent`/`SEC`/`OUT` controls, cooperative `STOP`, and champion export.
