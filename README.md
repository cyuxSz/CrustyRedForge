<div align="center">

<img src="docs/assets/logo.png" alt="CrustyRedForge logo" width="180" />

# CrustyRedForge

**Evolutionary `Rust ⇄ Blood` superoptimization engine — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence**,<br />
and minimize latency, Peak RSS, and binary size with configurable security profiles and target output languages.

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/CrustyRedForge/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/CrustyRedForge/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.2.0-dc2626?style=flat-square)](https://github.com/cyuxSz/CrustyRedForge/releases/tag/v1.2.0)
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

- **Immutable Bit-Exact Oracle (Gate 1):** Compiles your baseline kernel under the framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across deterministic boundary, property-based, mutational fuzzing, and adversarial probes (`--corpus-profile standard|security|stress`, including Unicode bidi/tags/C1, ANSI escapes, sparse IDs, and 32 KiB streams). Any single-byte mismatch triggers **delta-debugging input shrinking** and targeted **self-healing repair turns** preserving `(id, language, backend)`.
- **Iterative `Rust ⇄ Blood` Ping-Pong (`P1..Pn`):** Explores `N` diverse candidates per generation with stagnation-adaptive temperature (`0.25 → 0.72`) across **Blood `v0.0.22`** (zero lifetime ceremony, `@overflow(wrap)`, `@budget`, ~0.2 s `blood check`) and **Rust** (**Forge native** `forge build --release` for ~40–60 ms incremental builds vs **LLVM** `forge build --release --llvm` for peak SIMD/LTO), guided by a built-in **branchless digital-logic decoder / MUX / SWAR** optimization playbook.
- **Gate 1.5 Code Quality & Isolated Hardware Telemetry (Gate 2):** Penalizes compiler warnings (`-2 pts` each, capped at `-10`) and anti-DoS Peak RSS regressions (`>2.5×` baseline, `-25 pts`), while measuring `min`/`median`/`p95`/`stddev`/`jitter%` over cached shared `TempInputFile` descriptors, Peak RSS, page faults, `perf stat` (`IPC`, `cache_misses`, `branch_misses`), `blood profile`, `@budget`, and stripped binary size.
- **Rolling 2-Gen Build GC & Target-Scoped SQLite Memory:** Automatically reclaims build directories and `.shared_target` binaries older than `--keep-gens 2` (never touching `baseline/`, active champions, or original user files), exposes `redforge clean` + `redforge_clean_workspace`, and scopes `verified_rules` / `dead_ends` per target in SQLite.
- **Self-Hosted & Dogfooded (3×):** CrustyRedForge self-optimized [`corpus.rs`](crates/redforge-core/src/corpus.rs) (**-26.2% latency**) and twice self-optimized [`contract.rs`](crates/redforge-core/src/contract.rs): first **3.8×** (`v1.1.0`), then another **3.11× / -67.9%** (`v1.2.0`) using a safe `#![forbid(unsafe_code)]` 256-bit `[u64; 4]` decoder + 8-byte SWAR Mycroft gate that beat `unsafe` SSE2 16-byte SIMD (`30.86 ms` vs `32.61 ms`).

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.png" alt="CrustyRedForge v1.2.0 Evolutionary Pipeline Diagram" width="960" />
</div>

1. **Baseline & Cached Oracle Lock:** Compile the input kernel (`.rs` or `.blood`), generate the deterministic + adversarial corpus (`standard|security|stress`), pre-encode Gate 1/2 wires into cached shared `TempInputFile` descriptors, and lock the reference SHA-256 + baseline telemetry.
2. **Adaptive Beam Fan-Out (`P1..Pn`):** Query target-scoped SQLite `verified_rules` (target-first) and isolated `dead_ends`, escalating exploration temperature on stagnation while encouraging branchless decoders, LUTs, SWAR gates, or SIMD.
3. **Gate 1 (Parallel) + Self-Healing + Gate 1.5:** Validate with the 256-bit decoder + 8-byte SWAR lexer-aware security scanner (Rust + Blood ambient I/O & FFI), compile in an isolated `[workspace]` with shared `CARGO_TARGET_DIR`, count actionable warnings, and verify bit-exact SHA-256 under a zero-polling `Condvar` watchdog.
4. **Gate 2 + Rolling 2-Gen GC + Selection:** Benchmark bit-exact survivors sequentially, compute renormalized + Gate 1.5 scores (with anti-DoS RSS guard), reclaim stale build artifacts older than `gen - keep_gens`, preserve `best_for_output_lang`, and export the champion cleanly (even on `Ctrl+C` / UI `STOP`).

---

## Modes, Security Profiles, Corpus & GC Controls

| Control | Flag / UI | Options | Behavior |
| :--- | :--- | :--- | :--- |
| **Optimization Mode** | `--persistent` | `false` *(default)* / `true` | Standard stops after `patience = 2` (`min_delta = 1.5`). **Persistent** raises `patience = 8`, lowers `min_delta = 0.25`, escalates exploration temperature on stagnation, and runs up to `max(generations, 25)` rounds until convergence or cooperative `Ctrl+C` / UI `STOP`. |
| **Security Profile** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** enforces `#![forbid(unsafe_code)]`, `RUSTFLAGS="-F unsafe-code"`, lexer-aware Rust + Blood ambient I/O/FFI checks, and Linux `bwrap`/`prlimit` sandboxing. **`relaxed`** permits `unsafe` Rust / SIMD intrinsics end-to-end for max-perf exploration while preserving 100% bit-exact Gate 1 SHA-256. |
| **Target Output Language** | `--output-lang` | `auto` *(default)* / `rust` / `blood` | Allows intermediate `Rust ⇄ Blood` ping-pong exploration, tracks `best_for_output_lang` across every generation (immune to `beam.truncate`), and exports the final verified champion in **`rust`**, **`blood`**, or **`auto`**. |
| **Adversarial Corpus** | `--corpus-profile` | `standard` *(default)* / `security` / `stress` | Adds targeted security probes (Unicode bidi/tags/C1, ANSI escapes, path/delimiter traps) and anti-DoS stress inputs (sparse IDs `10_000_000` / `u64::MAX`, 32 KiB streaming payloads). |
| **Rolling Build GC** | `--keep-gens` / `clean` | `2` *(default)* / `0..N` | Automatically deletes candidate workspaces and `.shared_target` binaries older than `gen - keep_gens` without ever touching `baseline/`, active champions, or original user files. Run `redforge clean` anytime to reclaim disk space. |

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

| Internal Hot Path | SHA-256 Verified | Toolchain & Profile | Baseline → Champion | Peak RSS | Score Delta |
| :--- | :---: | :--- | :---: | :---: | :---: |
| [`corpus.rs`](crates/redforge-core/src/corpus.rs) (stack decimal + zero-copy slicing) | `ad87e29c1dcc…` ✓ | `forge-native` (`strict`) | `32.02 ms → 23.65 ms` (**-26.2%**) | `1,140 KB` | **`+15.6`** |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 1 (`[u16; 256]` dispatch + byte JSON) | `7b1d1f9e7e9f…` ✓ | `forge-native` (`strict`) | `57.77 ms → 15.14 ms` (**3.8× / -73.8%**) | **`1,076 KB` (-10.6%)** | **`+44.2`** |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 2 (`[u64; 4]` decoder + 8B SWAR vs SSE2) | `e93944fdc1a4…` ✓ | `forge-native` (`strict`) | **`96.09 ms → 30.86 ms` (3.11× / -67.9%)** *(beats `unsafe` SSE2 `32.61 ms`)* | `1,088 KB` | **`+33.6`** |

---

## Quickstart

```bash
# 1. Run unit + E2E integration tests (27/27)
cargo test --workspace

# 2. Check detected toolchains (Blood v0.0.22, Forge v0.2.3, Cargo, GNU time, perf)
cargo run --release -p redforge-cli -- doctor

# 3. Verify Blood v0.0.22 candidate bit-exact against Rust baseline
cargo run --release -p redforge-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/blood_candidate/src/main.blood \
  --backend blood

# 4. Run evolution with adversarial corpus & rolling 2-gen GC (dry-run or live LLM)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --corpus-profile security \
  --keep-gens 2 \
  --generations 2 \
  --max-repairs 2 \
  --export-champion exported_champion.rs \
  --dry-run

# 5. Persistent mode + Security Profile + Target Output Language (Ctrl+C exports partial best)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/blood_candidate/src/main.blood \
  --name my_kernel \
  --persistent \
  --corpus-profile stress \
  --security-profile strict \
  --output-lang rust          # auto | rust | blood

# 6. Reclaim build artifacts safely (never touches original sources or SQLite DB)
cargo run --release -p redforge-cli -- clean --workspace .redforge_tmp --keep-shared-cache

# 7. Launch native egui GPU interface
cargo run --release -p redforge-ui
```

---

## MCP Server & AI Agents

CrustyRedForge exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation (keyed by `(baseline_path, sha256, bench_scale)`), lexer-aware pre-compile validation, and full schema discovery for `persistent`, `security_profile`, `output_lang`, `corpus_profile`, `gc_keep_window`, `bench_scale`, and `max_repairs`:

```bash
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
```

- **MCP Tools:** `redforge_doctor`, `redforge_evaluate_candidate`, `redforge_run_evolve`, `redforge_record_rule`, `redforge_query_memory`, `redforge_clean_workspace`.
- **Agent Contract:** Read [`AGENTS.md`](AGENTS.md) for the mandatory `Rust ⇄ Blood v0.0.22` contract (`package.blood`, `[u8]` slices, zero `as` casts, `@overflow(wrap)`, `@budget` placement, branchless digital-logic decoder/MUX/SWAR patterns, and framed ABI [`contracts/abi_spec.md`](contracts/abi_spec.md)).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Blood `v0.0.22` + Forge `v0.2.3`, runs tests, verifies Blood bit-exact, evolves with `--corpus-profile security --keep-gens 2`, runs `redforge clean`, and uploads `redforge_report.json`, `redforge_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Blood `v0.0.22` + Forge automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to clone and evolve `cyuxSz/CrustyRedForge`.

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the **[MIT License](LICENSE)**.
