<div align="center">

<img src="docs/assets/logo.png" alt="CrustyRedForge logo" width="180" />

# CrustyRedForge

**Evolutionary multi-language (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) superoptimization engine & differential Arena — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence + two-stage safety verification**,<br />
and benchmark latency, Peak RSS, binary size, and AI token economics across systems languages.

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/CrustyRedForge/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/CrustyRedForge/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.4.0-dc2626?style=flat-square)](https://github.com/cyuxSz/CrustyRedForge/releases/tag/v1.4.0)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-111318?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Blood](https://img.shields.io/badge/Blood-v0.0.22-b91c1c?style=flat-square)](https://github.com/anomalyco/blood/releases/tag/v0.0.22)
[![Zig](https://img.shields.io/badge/Zig-0.14.0-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org/)
[![Forge](https://img.shields.io/badge/Forge-v0.2.3-1f2937?style=flat-square)](https://github.com/0xtlt/forge)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525b?style=flat-square)](LICENSE)

<sub>**English** · [Español](docs/readme/README_es.md) · [Português (Brasil)](docs/readme/README_pt-BR.md) · [简体中文](docs/readme/README_zh.md) · [日本語](docs/readme/README_ja.md)</sub>

<p>
  <a href="#how-it-works">How it works</a> ·
  <a href="#multi-language-adapters--two-stage-safety">Adapters &amp; Safety</a> ·
  <a href="#verified-benchmarks">Benchmarks &amp; Arena</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#mcp-server--ai-agents">MCP &amp; Agents</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<br />

<img src="docs/assets/banner.png" alt="CrustyRedForge v1.4.0 — Evolutionary Multi-Language Superoptimizer & Arena" width="960" />

</div>

---

## Why CrustyRedForge (Instead of Plain AI Alone)?

An LLM alone is a great hypothesis generator, but a poor judge: it guesses performance, misses subtle edge cases, wastes tokens on broken builds, and forgets failed attempts between sessions. **CrustyRedForge** closes the loop with deterministic bit-exact verification, two-stage memory safety, and real hardware + token telemetry:

- **Immutable Bit-Exact Oracle (Gate 1):** Compiles your baseline kernel under the framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across deterministic boundary, property-based, mutational fuzzing, and adversarial probes (`--corpus-profile standard|security|stress`, including Unicode bidi/tags/C1, ANSI escapes, sparse IDs, and 32 KiB streams). Any single-byte divergence, ASan/UBSan crash, or `ReleaseSafe` trap triggers **delta-debugging input shrinking** and targeted **self-healing repair turns** preserving `(id, language, backend)`.
- **Pluggable `LanguageAdapter` + Two-Stage Strict Safety:** Explores across **Rust** (`Forge` native & `LLVM` with `-F unsafe-code`), **Blood `v0.0.22`** (`blood check` + `@budget`), **Zig `0.14.0`** (`-OReleaseSafe` in Gate 1 → `-OReleaseFast` in Gate 2), **C17 / C++20** (`ASan+UBSan` in Gate 1 → `-O3` in Gate 2), and **Rattle** (`rattle-proved` enforced in `strict`), guided by a built-in **branchless digital-logic decoder / MUX / SWAR** playbook.
- **Differential Multi-Language Arena (`redforge arena`):** Benchmarks multiple languages head-to-head against the exact same immutable SHA-256 oracle, reporting Latency, Speedup, Peak RSS, Binary size, Safety guarantee, and isolated per-run AI **Tokenomics** (`prompt`, `completion`, `repair`, `speedup / 1k tokens`).
- **Gate 1.5 Quality + Rolling 2-Gen GC + Target-Scoped SQLite Memory:** Penalizes actionable compiler warnings (`-2 pts` each across Rust/Blood/Zig/Clang/GCC) and anti-DoS Peak RSS spikes (`>2.5×` baseline, `-25 pts`), automatically reclaims stale build artifacts older than `--keep-gens 2` (never touching original files or `baseline/`), and isolates `verified_rules` / `dead_ends` per target in SQLite.
- **Self-Hosted & Dogfooded (4×):** CrustyRedForge self-optimized [`corpus.rs`](crates/redforge-core/src/corpus.rs) (**-26.2%**), [`contract.rs`](crates/redforge-core/src/contract.rs) twice (**3.8×** in `v1.1.0`, then another **3.11×** in `v1.2.0` beating `unsafe` SSE2), and [`compiler.rs::count_compiler_warnings`](crates/redforge-core/src/compiler.rs) (**7.16×** in `v1.4.0`, where cross-language Arena feedback against C17/Zig inspired a 32-byte SWAR anchor-jump in `#![forbid(unsafe_code)]` Rust that beat C17 `-O3`).

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.png" alt="CrustyRedForge v1.4.0 Multi-Language Pipeline Diagram" width="960" />
</div>

1. **Baseline & Cached Oracle Lock:** Compile the baseline kernel in any supported language, generate the deterministic + adversarial corpus (`standard|security|stress`), cache Gate 1/2 wires in shared `TempInputFile` descriptors, and lock the reference SHA-256 + baseline telemetry.
2. **Adaptive Beam Fan-Out (`P1..Pn`) or Arena (`redforge arena`):** Query target-scoped SQLite `verified_rules` and isolated `dead_ends`, track isolated per-run & per-language tokens via `RunTokenTracker`, and generate candidates across `--explore rust,blood,zig,c`.
3. **Gate 1 (Parallel) + Two-Stage Safety + Gate 1.5:** Validate with the 256-bit `[u64; 4]` + 8B SWAR lexer-aware scanner, compile via each language's `LanguageAdapter`, count warnings with the 7.16× dogfooded 32B SWAR scanner, and verify bit-exact SHA-256 under a zero-polling `Condvar` watchdog with per-adapter sandbox policies (`bwrap`/`prlimit`).
4. **Gate 2 + Rolling 2-Gen GC + Export:** Benchmark bit-exact survivors sequentially on the optimized binary (re-verifying SHA-256!), apply Gate 1.5 warning & anti-DoS RSS penalties, reclaim artifacts older than `gen - keep_gens`, and export the champion cleanly (even on `Ctrl+C` / UI `STOP`).

---

## Multi-Language Adapters & Two-Stage Safety

| Language | Backends | Gate 1 (`strict`) | Gate 2 (`strict`) | Safety Guarantee Label |
| :--- | :--- | :--- | :--- | :--- |
| **Rust** | `forge`, `llvm` | `RUSTFLAGS="-F unsafe-code"` | Same binary (`--release`) | `forbid(unsafe)` |
| **Blood** | `blood` | `blood check` + `@budget` + `blood build --release --lto=thin` | Same binary + `blood profile` | `blood-check+@budget` |
| **Zig** | `zig-safe`, `zig-fast` | `zig build-exe -OReleaseSafe` *(bounds & overflow traps)* | `zig build-exe -OReleaseFast -fstrip` *(re-checks SHA-256)* | `zig-ReleaseSafe->Fast` |
| **C (C17)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C-ASan+UBSan->O3` |
| **C++ (C++20)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C++-ASan+UBSan->O3` |
| **Rattle** *(Tier 2)* | `rattle-proved`, `rattle-unproved` | `rattle build` (`rattle-unproved` **blocked** in `strict`) | Same proved binary | `rattle-PROVED` |

---

## Modes, Security Profiles, Corpus & GC Controls

| Control | Flag / UI | Options | Behavior |
| :--- | :--- | :--- | :--- |
| **Exploration Languages** | `--explore` | `rust,blood,zig,c,cpp,rattle` | Comma-separated languages explored during evolution (defaults to available `rust,blood`). |
| **Optimization Mode** | `--persistent` | `false` *(default)* / `true` | Standard stops after `patience = 2` (`min_delta = 1.5`). **Persistent** raises `patience = 8`, lowers `min_delta = 0.25`, escalates temperature on stagnation, and runs up to `max(generations, 25)` rounds until convergence or `Ctrl+C` / UI `STOP`. |
| **Security Profile** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** enforces `-F unsafe-code`, `ASan+UBSan`, `ReleaseSafe`, `rattle-proved`, and lexer-aware ambient I/O/FFI checks. **`relaxed`** permits `unsafe`/SIMD/`rattle-unproved` while keeping 100% bit-exact Gate 1 SHA-256. |
| **Target Output Language** | `--output-lang` | `auto` *(default)* / `rust` / `blood` / `zig` / `c` / `cpp` / `rattle` | Allows intermediate cross-language exploration, preserves `best_for_output_lang` across every generation, and exports the final verified champion in the requested language. |
| **Adversarial Corpus** | `--corpus-profile` | `standard` *(default)* / `security` / `stress` | Injects Unicode bidi/tags/C1, ANSI escapes, path/delimiter traps, sparse IDs (`10_000_000` / `u64::MAX`), and 32 KiB streaming probes. |
| **Rolling Build GC** | `--keep-gens` / `clean` | `2` *(default)* / `0..N` | Automatically deletes candidate workspaces and `.shared_target` binaries older than `gen - keep_gens` without ever touching `baseline/` or original files. Run `redforge clean` anytime. |

---

## Native GPU UI (`redforge-ui`)

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="CrustyRedForge v1.4.0 native Bayer-dithered UI" width="960" />
  <br />
  <sub><em><code>redforge-ui</code> (native <code>egui</code> app in <code>#![forbid(unsafe_code)]</code> Rust): Option F emblem, 6-toolchain status badges (<code>CARGO</code>, <code>FORGE</code>, <code>BLOOD</code>, <code>ZIG</code>, <code>C/C++</code>, <code>RATTLE</code>), Bayer-dithered liquid-blood beam lines (0 textures, 0 heap allocs/frame), <code>CORPUS: STD|SEC|STRESS</code>, <code>SEC: STRICT|RELAXED</code>, <code>OUT: AUTO|RUST|BLOOD|ZIG|C|C++|RATTLE</code>, <code>CLEAN</code>, <code>STOP</code>, Gate 1.5 alerts, and per-run AI token counters.</em></sub>
</div>

---

## Verified Benchmarks

### 1. Multi-Language Differential Arena — `kv_hash_kernel` (`strict` · `security` · 496 frames × 12)

All 6 compiled builds verified **bit-exact** (`SHA-256: 8947bd4462660cb5…`) on Linux x86\_64 (`Rust 1.100`, `Forge v0.2.3`, `Blood v0.0.22`, `Zig 0.14.0`, `Clang 18.1.3` / `GCC 13.3` ASan):

| ID | Language | Backend | Safety Guarantee | Gate 1 | Median | Speedup | Peak RSS | Binary | Score |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` | `rust` | `forge-native` *(baseline)* | `forbid(unsafe)` | `BIT-EXACT ✓` | `67.942 ms` | `0.96×` | `1,204 KB` | `349,792 B` | `-4.3` |
| `P2` | `rust` | `forge-llvm` *(baseline)* | `forbid(unsafe)` | `BIT-EXACT ✓` | `79.578 ms` | `0.82×` | `1,204 KB` | `331,848 B` | `-13.6` |
| `P3` | `blood` | `blood-0.0.22` | `blood-check+@budget` | `BIT-EXACT ✓` | `24.018 ms` | **2.72×** | `8,328 KB` | `111,472 B` | `-53.4` *(anti-DoS RSS)* |
| `P4` | `zig` | `zig-0.14.0-safe->fast` | `zig-ReleaseSafe->Fast` | `BIT-EXACT ✓` | `21.592 ms` | **3.02×** | **`128 KB`** | `21,168 B` | **`+77.3` (winner)** |
| `P5` | `c` | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | **`20.472 ms`** | **3.19×** | `512 KB` | **`14,576 B`** | **`+66.6`** |
| `P6` | `cpp` | `clang++-c++20-asan->O3` | `C++-ASan+UBSan->O3` | `BIT-EXACT ✓` | `21.372 ms` | **3.05×** | `1,664 KB` | `14,688 B` | `+30.3` |

### 2. Cross-Language Self-Optimization Dogfooding — `compiler.rs::count_compiler_warnings` (`v1.4.0`)

Arena benchmark over **499 frames × 25** (real Rust/Clang/GCC diagnostic logs + `--corpus-profile security`, `SHA-256: acef73d1cd5ba65e…`). Discovering that C17 (`7.02×`) and Zig (`4.03×`) beat our two-pass scanner inspired a single-pass **32-byte SWAR anchor-jump** (`b'w'`) backported into `#![forbid(unsafe_code)]` Rust:

| Variant | Backend | Safety | Gate 1 | Median | Speedup | Peak RSS | Binary |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rust Baseline** (`compiler.rs` v1.2) | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `127.308 ms` | `1.00×` | `1,144 KB` | `356,240 B` |
| **Blood `v0.0.22`** (anchor-jump) | `blood-0.0.22` | `blood-check+@budget` | `BIT-EXACT ✓` | `28.061 ms` | **4.54×** | `23,432 KB` | `114,544 B` |
| **Zig `0.14.0`** | `zig-0.14.0-safe->fast` | `zig-ReleaseSafe->Fast` | `BIT-EXACT ✓` | `31.622 ms` | **4.03×** | **`128 KB`** | `22,896 B` |
| **C17 (`memchr` AVX2)** | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | `18.136 ms` | **7.02×** | `768 KB` | **`14,576 B`** |
| **Rust 32B SWAR Anchor** *(Forge)* | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `22.410 ms` | **5.68×** | `1,204 KB` | `355,096 B` |
| **Rust 32B SWAR Anchor** *(LLVM — integrated)* | `forge-llvm` | `forbid(unsafe)` | `BIT-EXACT ✓` | **`17.793 ms`** | **7.16×** | `1,204 KB` | `334,248 B` |

### 3. Cumulative Core Dogfooding History (`redforge-core`)

| Internal Hot Path | SHA-256 Verified | Profile | Baseline → Champion |
| :--- | :---: | :--- | :---: |
| [`corpus.rs`](crates/redforge-core/src/corpus.rs) (stack decimal + zero-copy slicing, `v1.0.4`) | `ad87e29c1dcc…` ✓ | `strict` | `32.02 ms → 23.65 ms` (**-26.2%**) |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 1 (`[u16; 256]` dispatch + byte JSON, `v1.1.0`) | `7b1d1f9e7e9f…` ✓ | `strict` | `57.77 ms → 15.14 ms` (**3.80×**) |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 2 (`[u64; 4]` decoder + 8B SWAR vs SSE2, `v1.2.0`) | `e93944fdc1a4…` ✓ | `strict` | `96.09 ms → 30.86 ms` (**3.11×**, beats `unsafe` SSE2) |
| [`compiler.rs`](crates/redforge-core/src/compiler.rs) (32B SWAR anchor-jump via 6-way Arena, `v1.4.0`) | `acef73d1cd5b…` ✓ | `strict` | **`127.31 ms → 17.79 ms` (7.16×, beats C17 `-O3`)** |

---

## Quickstart

```bash
# 1. Run unit + multi-language E2E integration tests (32/32)
cargo test --workspace

# 2. Check detected toolchains (Rust, Forge, Blood, Zig, Clang/GCC, Rattle, GNU time, perf)
cargo run --release -p redforge-cli -- doctor

# 3. Run the 6-way Multi-Language Differential Arena (Rust Forge/LLVM · Blood · Zig · C · C++)
cargo run --release -p redforge-cli -- arena \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --entry rust:forge:examples/kernels/rust_baseline/src/main.rs \
  --entry rust:llvm:examples/kernels/rust_baseline/src/main.rs \
  --entry blood:blood:examples/kernels/blood_candidate/src/main.blood \
  --entry zig:zig-fast:examples/kernels/zig_candidate/src/main.zig \
  --entry c:clang:examples/kernels/c_candidate/src/main.c \
  --entry cpp:clang:examples/kernels/cpp_candidate/src/main.cpp \
  --security-profile strict \
  --corpus-profile security \
  --report-md arena_report.md

# 4. Evolve across multiple languages and export the winning strict Rust champion
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel \
  --explore rust,blood,zig,c \
  --output-lang rust \
  --corpus-profile security \
  --security-profile strict \
  --keep-gens 2 \
  --generations 2 \
  --export-champion exported_champion.rs \
  --dry-run

# 5. Evaluate any single candidate (.rs, .blood, .zig, .c, .cpp, .rtl) bit-exact
cargo run --release -p redforge-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/c_candidate/src/main.c \
  --security-profile strict

# 6. Reclaim build artifacts safely (never touches original sources or SQLite DB)
cargo run --release -p redforge-cli -- clean --workdir .redforge_tmp --keep-shared-cache

# 7. Launch native egui GPU interface
cargo run --release -p redforge-ui
```

---

## MCP Server & AI Agents

CrustyRedForge exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation, lexer-aware pre-compile validation, and multi-language schema discovery:

```bash
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
```

- **MCP Tools (7):** `redforge_doctor`, `redforge_evaluate_candidate`, `redforge_run_evolve`, `redforge_run_arena`, `redforge_record_rule`, `redforge_query_memory`, `redforge_clean_workspace`.
- **Agent Contract:** Read [`AGENTS.md`](AGENTS.md) for the multi-language rules (`Rust`, `Blood v0.0.22`, `Zig 0.14`, `C17/C++20 ASan+UBSan`, `Rattle`, branchless digital-logic/SWAR patterns, and framed ABI [`contracts/abi_spec.md`](contracts/abi_spec.md)).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Rust, Forge `v0.2.3`, Blood `v0.0.22`, Zig `0.14.0`, Clang, and GCC, runs 32 tests, executes the 6-way strict `redforge arena`, runs `evolve` + `clean`, and uploads `arena_report.{md,json}`, `redforge_report.json`, `redforge_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Forge + Blood `v0.0.22` + Zig `0.14.0` + Clang/GCC automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to run `redforge arena` and `redforge evolve` on `cyuxSz/CrustyRedForge`.

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the **[MIT License](LICENSE)**.
