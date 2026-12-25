<div align="center">

<img src="docs/assets/logo.png" alt="CrustyRedForge logo" width="180" />

# CrustyRedForge

**Evolutionary `Rust ⇄ Blood` superoptimization engine — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence**,<br />
and minimize latency, Peak RSS, and binary size with configurable security profiles and target output languages.

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/CrustyRedForge/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/CrustyRedForge/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.1.0-dc2626?style=flat-square)](https://github.com/cyuxSz/CrustyRedForge/releases/tag/v1.1.0)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-111318?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Blood](https://img.shields.io/badge/Blood-v0.0.22-b91c1c?style=flat-square)](https://github.com/anomalyco/blood/releases/tag/v0.0.22)
[![Forge](https://img.shields.io/badge/Forge-v0.2.3-1f2937?style=flat-square)](https://github.com/0xtlt/forge)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525b?style=flat-square)](LICENSE)

<sub>**English** · [Español](docs/readme/README_es.md) · [Português (Brasil)](docs/readme/README_pt-BR.md) · [简体中文](docs/readme/README_zh.md) · [日本語](docs/readme/README_ja.md)</sub>

<p>
  <a href="#how-it-works">How it works</a> ·
  <a href="#modes-security-profiles--output-language">Modes &amp; Flags</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#mcp-server--ai-agents">MCP &amp; Agents</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<br />

<img src="docs/assets/banner.png" alt="CrustyRedForge — Evolutionary Rust ⇄ Blood Superoptimizer" width="960" />

</div>

---

## Why CrustyRedForge (Instead of Plain AI Alone)?

An LLM alone is a great hypothesis generator, but a poor judge: it guesses performance, misses subtle edge cases, and forgets failed attempts between sessions. **CrustyRedForge** closes the loop with deterministic verification and real hardware telemetry:

- **Immutable Bit-Exact Oracle (Gate 1):** Compiles your baseline kernel under the framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across 492 boundary, property-based, and mutational fuzzing frames. Any single-byte mismatch triggers **delta-debugging input shrinking** (down to the minimal failing bytes) and targeted **self-healing repair turns** preserving `(id, language, backend)`.
- **Iterative `Rust ⇄ Blood` Ping-Pong (`P1..Pn`):** Explores `N` diverse candidates per generation across **Blood `v0.0.22`** (no lifetime ceremony, `@overflow(wrap)`, `@budget`, ~0.2 s `blood check`) and **Rust** (**Forge native** `forge build --release` for ~40–60 ms incremental builds vs **LLVM** `forge build --release --llvm` for peak SIMD/LTO).
- **Isolated Hardware Telemetry (Gate 2):** Measures `min`/`median`/`p95`/`stddev` via a shared `TempInputFile` (zero per-iteration input clones), Peak RSS, minor/major page faults (`/usr/bin/time` or Windows fallback), `perf stat` (`instructions`, `cycles`, `IPC`, `cache_misses`, `branch_misses`), `blood profile`, `@budget`, and stripped binary size.
- **Persistent Evolutionary Memory (`SQLite`):** Deduplicates and indexes both `verified_rules` and `dead_ends` across runs so agents and future generations build on proven wins and never repeat broken mutations.
- **Self-Hosted & Dogfooded:** CrustyRedForge optimized both its own [`corpus.rs`](crates/redforge-core/src/corpus.rs) hot path (**-26.2% latency**) and its [`contract.rs`](crates/redforge-core/src/contract.rs) security scanner + JSON extractor (**3.8× / -73.8% latency**, single-pass lexer-aware `[u16; 256]` dispatch + raw-byte brace balancing).

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.png" alt="CrustyRedForge v1.1.0 Evolutionary Pipeline Diagram" width="960" />
</div>

1. **Baseline & Oracle Lock:** Compile the input kernel (`.rs` or `.blood`), generate the deterministic 492-frame corpus, and lock the reference SHA-256 + baseline latency/RSS/binary telemetry.
2. **Parallel Beam Fan-Out (`P1..Pn`):** Each generation proposes `N` distinct rewrites across Blood `v0.0.22`, Rust/Forge native, and Rust/LLVM, informed by deduplicated SQLite `verified_rules` and `dead_ends`.
3. **Gate 1 (Parallel) + Self-Healing:** Validate with the zero-alloc lexer-aware security scanner (Rust + Blood ambient I/O & FFI), compile in an isolated `[workspace]` with a shared `CARGO_TARGET_DIR`, and verify bit-exact SHA-256 under a zero-polling `Condvar` watchdog. Failures feed compiler `stderr` or delta-shrunk `shrunk_hex` into up to `max_repairs` repair turns.
4. **Gate 2 (Sequential Isolated) + Selection:** Benchmark bit-exact survivors sequentially over a shared `TempInputFile`, compute renormalized composite scores (with balanced cross-language binary-size clamping), promote top-`K` diverse parents into the beam, preserve `best_for_output_lang` across truncation, and export the champion cleanly (even on `Ctrl+C` / UI `STOP`).

---

## Modes, Security Profiles & Output Language

| Control | Flag / UI | Options | Behavior |
| :--- | :--- | :--- | :--- |
| **Optimization Mode** | `--persistent` | `false` *(default)* / `true` | Standard stops after `patience = 2` (`min_delta = 1.5`). **Persistent** raises `patience = 8`, lowers `min_delta = 0.25`, and runs up to `max(generations, 25)` rounds until convergence or cooperative `Ctrl+C` / UI `STOP` (exporting the best champion found so far). |
| **Security Profile** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** enforces `#![forbid(unsafe_code)]`, `RUSTFLAGS="-F unsafe-code"`, lexer-aware Rust + Blood ambient I/O/FFI checks, and Linux `bwrap`/`prlimit` sandboxing. **`relaxed`** permits `unsafe` Rust / SIMD intrinsics end-to-end for extreme max-perf while still enforcing 100% bit-exact Gate 1 SHA-256. |
| **Target Output Language** | `--output-lang` | `auto` *(default)* / `rust` / `blood` | Allows intermediate `Rust ⇄ Blood` ping-pong exploration, tracks `best_for_output_lang` across every generation (immune to `beam.truncate`), and exports the final verified champion in **`rust`**, **`blood`**, or **`auto`**. |

---

## Native GPU UI (`redforge-ui`)

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="CrustyRedForge native Bayer-dithered UI" width="960" />
  <br />
  <sub><em><code>redforge-ui</code> (native <code>egui</code> app in <code>#![forbid(unsafe_code)]</code> Rust): Option F emblem, vertical <code>P1..Pn</code> Bayer-dithered glossy liquid-blood beam lines (0 textures, 0 heap allocs/frame, 0% idle CPU), <code>Persistent</code>, <code>SEC: STRICT|RELAXED</code>, <code>OUT: AUTO|RUST|BLOOD</code>, cooperative <code>STOP</code>, hardware telemetry, and SQLite memory browser.</em></sub>
</div>

---

## Verified Benchmarks

### 1. Reference Kernel (`kv_hash_kernel`) — 4-Way Comparison

All 4 builds verified **492 / 492 frames bit-exact** (`SHA-256: 88109a5f5fedf61f3d9b2c4bab256028212852714d3904d806646621748840be`) on Linux x86\_64:

| Variant | Toolchain | Gate 1 (492 frames) | Median | Peak RSS | Binary Size | Score Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rust Baseline** | `cargo` (LLVM) | `BIT-EXACT ✓` | `11.78 ms` | `1,136 KB` | `349,792 B` | `0.0` (ref) |
| **Blood `v0.0.22`** | `blood build --release --lto=thin` | `BIT-EXACT ✓` | `13.48 ms` | `1,280 KB` | **`111,472 B` (-68.1%)** | **`+22.4`** |
| **Rust Forge (`P1`)** | `forge build --release` | `BIT-EXACT ✓` | `7.54 ms` (-36.0%) | **`1,012 KB` (-10.9%)** | `352,104 B` | **`+23.6`** |
| **Rust LLVM (`P2`)** | `forge build --release --llvm` | `BIT-EXACT ✓` | **`6.96 ms` (-40.9%)** | `1,076 KB` (-5.3%) | `332,144 B` (-5.0%) | **`+24.9`** |

### 2. Self-Optimization Dogfooding (Inside `redforge-core`)

| Internal Hot Path | SHA-256 Verified | Toolchain | Baseline → Champion | Peak RSS | Score Delta |
| :--- | :---: | :--- | :---: | :---: | :---: |
| [`corpus.rs`](crates/redforge-core/src/corpus.rs) (stack decimal + zero-copy slicing) | `ad87e29c1dcc…` ✓ | `forge-native` | `32.02 ms → 23.65 ms` (**-26.2%**) | `1,140 KB` | **`+15.6`** |
| [`contract.rs`](crates/redforge-core/src/contract.rs) (`[u16; 256]` dispatch + byte JSON) | `7b1d1f9e7e9f…` ✓ | `forge-native` | **`57.77 ms → 15.14 ms` (3.8× / -73.8%)** | **`1,076 KB` (-10.6%)** | **`+44.2`** |

---

## Quickstart

```bash
# 1. Run unit + E2E integration tests (21/21)
cargo test --workspace

# 2. Check detected toolchains (Blood v0.0.22, Forge v0.2.3, Cargo, GNU time, perf)
cargo run --release -p redforge-cli -- doctor

# 3. Verify Blood v0.0.22 candidate bit-exact against Rust baseline
cargo run --release -p redforge-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/blood_candidate/src/main.blood \
  --backend blood

# 4. Run standard evolution (offline dry-run or live LLM via REDFORGE_API_KEY)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --generations 2 \
  --max-repairs 2 \
  --export-champion exported_champion.rs \
  --dry-run

# 5. Persistent mode + Security Profile + Target Output Language (Ctrl+C exports partial best)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/blood_candidate/src/main.blood \
  --name my_kernel \
  --persistent \
  --security-profile strict \
  --output-lang rust          # auto | rust | blood

# 6. Launch native egui GPU interface
cargo run --release -p redforge-ui
```

---

## MCP Server & AI Agents

CrustyRedForge exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation (keyed by `(baseline_path, sha256, bench_scale)`), lexer-aware pre-compile validation, and full schema discovery for `persistent`, `security_profile`, `output_lang`, `bench_scale`, and `max_repairs`:

```bash
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
```

- **MCP Tools:** `redforge_doctor`, `redforge_evaluate_candidate`, `redforge_run_evolve`, `redforge_record_rule`, `redforge_query_memory`.
- **Agent Contract:** Read [`AGENTS.md`](AGENTS.md) for the mandatory `Rust ⇄ Blood v0.0.22` contract (`package.blood`, `[u8]` slices, zero `as` casts, `@overflow(wrap)`, `@budget` placement, and framed ABI [`contracts/abi_spec.md`](contracts/abi_spec.md)).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Blood `v0.0.22` + Forge `v0.2.3`, runs tests, verifies Blood bit-exact, evolves, and uploads `redforge_report.json`, `redforge_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Blood `v0.0.22` + Forge automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to clone and evolve `cyuxSz/CrustyRedForge`.

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the **[MIT License](LICENSE)**.
