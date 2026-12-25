<div align="center">

<img src="docs/assets/logo.png" alt="CrustyRedForge logo" width="180" />

# CrustyRedForge

**Evolutionary `Rust ⇄ Blood` superoptimization engine — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence**,<br />
and minimize latency, Peak RSS, and binary size with zero `unsafe`.

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/CrustyRedForge/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/CrustyRedForge/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.0.3-dc2626?style=flat-square)](https://github.com/cyuxSz/CrustyRedForge/releases/tag/v1.0.3)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-111318?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Blood](https://img.shields.io/badge/Blood-v0.0.22-b91c1c?style=flat-square)](https://github.com/anomalyco/blood/releases/tag/v0.0.22)
[![Forge](https://img.shields.io/badge/Forge-v0.2.3-1f2937?style=flat-square)](https://github.com/0xtlt/forge)
[![License](https://img.shields.io/badge/license-MIT-52525b?style=flat-square)](LICENSE)

<p>
  <a href="#how-it-works">How it works</a> ·
  <a href="#methodology-p1pn-beam-search">P1..Pn Methodology</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#mcp-server--ai-agents">MCP &amp; Agents</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

<br />

<img src="docs/assets/banner.png" alt="CrustyRedForge — Evolutionary Rust ⇄ Blood Superoptimizer" width="960" />

</div>

---

## What CrustyRedForge does

Optimizing hot-path systems code usually forces a trade-off between safety, exploration speed, and compiler feedback. **CrustyRedForge** automates the full **`Rust ⇄ Blood`** superoptimization loop (`Blood1 → Rust1 (Forge) → Blood2 → ... → LLVM`):

- **Immutable Bit-Exact Oracle (Gate 1):** Compiles your baseline kernel under a deterministic framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across 492 boundary, property-based, and mutational fuzzing frames. Any single-byte mismatch triggers **delta-debugging input shrinking** and targeted **self-healing repair turns**.
- **Multi-Candidate Exploration (`P1..Pn`):** Generates `N` diverse candidates per generation across **Blood `v0.0.22`** (fast architectural exploration with typed effects, `@overflow(wrap)`, `@budget`, and ~0.2s `blood check`) and **Rust** (comparing **Forge native** `forge build --release` for ~40–60 ms incremental builds vs **LLVM** `forge build --release --llvm` for peak SIMD/LTO speed), strictly enforcing `#![forbid(unsafe_code)]` via `RUSTFLAGS="-F unsafe-code"`.
- **Isolated Hardware Telemetry (Gate 2):** Measures `min`/`median`/`p95`/`stddev`, Peak RSS, minor/major page faults (`/usr/bin/time` or Windows RSS fallback), `perf stat` (`instructions`, `cycles`, `IPC`, `cache_misses`, `branch_misses`), `blood profile`, `@budget`, and stripped binary size.
- **Persistent Evolutionary Memory (`SQLite`):** Saves `verified_rules` and `dead_ends` across runs so future generations build on proven wins and never repeat failed mutations.
- **CLI, MCP Server & Native GPU UI:** Run headless in CI/Codespaces/Kaggle (`redforge evolve`), plug directly into coding agents via JSON-RPC 2.0 (`redforge mcp`), or drive runs visually with `redforge-ui` (`egui`).

---

## UI Preview (`redforge-ui`)

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="CrustyRedForge native Bayer-dithered UI" width="960" />
  <br />
  <sub><em><code>redforge-ui</code> (native <code>egui</code> desktop interface in `#![forbid(unsafe_code)]` Rust): Option F emblem, vertical <code>P1..Pn</code> Bayer-dithered glossy liquid-blood beam lines (0 textures, 0 heap allocs/frame, 0% CPU when idle), vertical oracle line, cooperative STOP/CANCEL, hardware telemetry, and SQLite memory browser.</em></sub>
</div>

---

## Methodology: `P1..Pn` Beam Search

Instead of mutating a single candidate linearly, CrustyRedForge maintains a **beam of top-`K` diverse champions** across generations:

1. **Seed & Oracle:** Build the baseline kernel, generate a deterministic corpus (edge cases + property frames + fuzzing), and lock the reference SHA-256 + baseline telemetry.
2. **Parallel Fan-Out (`P1..Pn`):** Each generation proposes `N` candidates (`P1, P2, ..., Pn`) spanning different strategies (SoA layouts, zero-copy slices, bitmasks, branchless loops) and targets (`Blood v0.0.22`, `Rust/Forge`, `Rust/LLVM`).
3. **Gate 1 + Self-Healing:** Every candidate is validated against the security contract, compiled in an isolated workspace with a shared `CARGO_TARGET_DIR`, and tested bit-for-bit under a low-overhead `Condvar` watchdog. Failing candidates receive either compiler `stderr` or a **delta-shrunk minimal counterexample** for up to `max_repairs` targeted repair turns while preserving `(id, language, backend)`.
4. **Gate 2 + Selection:** Bit-exact survivors are benchmarked sequentially in isolation, scored with renormalized composite weights (latency, Peak RSS, binary size, GPU/HW metrics), and promoted into the beam with convergence patience (`patience = 2`).
5. **Memory Distillation:** Winning strategies are persisted into `verified_rules` and rejected patterns into `dead_ends` in SQLite.

---

## Verified Benchmarks

Reference kernel ([`examples/kernels/rust_baseline/src/main.rs`](examples/kernels/rust_baseline/src/main.rs) vs [`examples/kernels/blood_candidate/src/main.blood`](examples/kernels/blood_candidate/src/main.blood)) — all 4 builds verified **492 / 492 frames bit-exact** (`SHA-256: 88109a5f5fedf61f3d9b2c4bab256028212852714d3904d806646621748840be`) on Linux x86\_64:

| Variant | Toolchain | Gate 1 (492 frames) | Median | Peak RSS | Binary Size | Score Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rust Baseline** | `cargo` (LLVM) | `BIT-EXACT ✓` | `11.78 ms` | `1,136 KB` | `349,792 B` | `0.0` (ref) |
| **Blood `v0.0.22`** | `blood build --release --lto=thin` | `BIT-EXACT ✓` | `13.48 ms` | `1,280 KB` | **`111,472 B` (-68.1%)** | **`+22.4`** |
| **Rust Forge (`P1`)** | `forge build --release` | `BIT-EXACT ✓` | `7.54 ms` (-36.0%) | **`1,012 KB` (-10.9%)** | `352,104 B` | **`+23.6`** |
| **Rust LLVM (`P2`)** | `forge build --release --llvm` | `BIT-EXACT ✓` | **`6.96 ms` (-40.9%)** | `1,076 KB` (-5.3%) | `332,144 B` (-5.0%) | **`+24.9`** |

---

## How it works

```mermaid
flowchart LR
    A["Baseline Kernel<br/>(Rust or Blood)"] --> B["Immutable Oracle<br/>SHA-256 + 492 Frames"]
    B --> C["Beam Search<br/>P1..Pn (Blood ⇄ Rust)"]
    C --> D{"Gate 1 (Parallel)<br/>Bit-Exact + Watchdog"}
    D -- "Mismatch / Compile Error" --> E["Delta-Debug Shrinker<br/>+ Self-Healing Repair"]
    E --> C
    D -- "Bit-Exact ✓" --> F["Gate 2 (Isolated)<br/>RSS · perf · Binary Size"]
    F --> G[("SQLite Memory<br/>verified_rules & dead_ends")]
    G --> C
```

---

## Quickstart

```bash
# 1. Run unit + E2E integration tests
cargo test --workspace

# 2. Check detected toolchains (Blood v0.0.22, Forge v0.2.3, Cargo, GNU time, perf)
cargo run --release -p redforge-cli -- doctor

# 3. Verify Blood v0.0.22 candidate bit-exact against Rust baseline
cargo run --release -p redforge-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/blood_candidate/src/main.blood \
  --backend blood

# 4. Run evolutionary superoptimization (standard or relentless --persistent mode)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --generations 2 \
  --max-repairs 2 \
  --export-champion exported_champion.rs \
  --dry-run

# 4b. Persistent mode with strict security (default) vs relaxed max-perf (unsafe/SIMD allowed, bit-exact Gate 1 still mandatory)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --persistent \
  --security-profile strict   # or: --security-profile relaxed

# 5. Launch native egui GPU interface (with Persistent & SEC: STRICT/RELAXED controls)
cargo run --release -p redforge-ui
```

---

## MCP Server & AI Agents

CrustyRedForge exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation and pre-compile contract validation:

```bash
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
```

See [`AGENTS.md`](AGENTS.md) for the mandatory `Rust ⇄ Blood v0.0.22` agent contract (`package.blood` manifest rules, zero `as` casts, `@overflow(wrap)`, `@budget` placement, and binary ABI framing).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Blood `v0.0.22` + Forge `v0.2.3`, runs tests, verifies Blood bit-exact, evolves, and uploads `redforge_report.json`, `redforge_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Blood `v0.0.22` + Forge automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to clone and evolve `cyuxSz/CrustyRedForge`.
