<div align="center">

<img src="docs/assets/logo.png" alt="KOVAL logo: a hammer striking an anvil inside a blue hexagon" width="256" />

<img src="docs/assets/banner.png" alt="KOVAL. Faster code in any language. Same output, bit for bit. Less power, same work." width="960" />

# KOVAL

**Evolutionary multi-language (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) superoptimization engine & differential Arena — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence + two-stage safety & capability isolation**,<br />
and benchmark latency, Peak RSS, binary size, hardware/Blood profiles, and AI token economics across systems languages.

<sub>Formerly CrustyRedForge. The command and crates are still called <code>redforge</code>.</sub>

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/KOVAL/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/KOVAL/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.6.0-2454ff?style=flat-square)](https://github.com/cyuxSz/KOVAL/releases/tag/v1.6.0)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-111318?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Blood](https://img.shields.io/badge/Blood-v0.0.23-b91c1c?style=flat-square)](https://github.com/anomalyco/blood/releases/tag/v0.0.23)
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

</div>

---

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="KOVAL desktop app: the arena compares seven versions of the same program and Zig wins" width="960" />
  <br />
  <sub>Preview of the desktop app in development. Seven versions of one program, all with the same output; measured on Linux with Blood 0.0.24.</sub>
</div>

---

## Why KOVAL (Instead of Plain AI Alone)?

An LLM alone is a great hypothesis generator, but a poor judge: it guesses performance, misses subtle edge cases, wastes tokens on broken builds, and forgets failed attempts between sessions. **KOVAL** closes the loop with deterministic bit-exact verification, capability & environment isolation, automated PR/CodeRabbit review learning, and real hardware + token telemetry:

- **Immutable Bit-Exact Oracle (Gate 1) + Full Env/Secret Isolation:** Compiles your baseline kernel under the framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across deterministic boundary, property-based, mutational fuzzing, and adversarial probes (`--corpus-profile standard|security|stress`). Every candidate runs inside `env_clear()` + `bwrap --clearenv` / `prlimit`, and every compiler invocation strips host API keys/tokens so untrusted code can never read secrets. Any single-byte divergence, ASan/UBSan crash, or `ReleaseSafe` trap triggers **delta-debugging input shrinking** and targeted **self-healing repair turns** preserving `(id, language, backend)`.
- **Pluggable `LanguageAdapter` + Compiler-Enforced Sandboxing:** Explores across **Rust** (`Forge` native & `LLVM` with `-F unsafe-code`), **Blood `v0.0.23`** (`package.blood` locked to `caps: [.Stdio]` + `test_caps: []`, `blood check`, real `blood profile --alloc --heap-live`, and workspace-scoped `BLOOD_CACHE_DIR` with automatic orphan `v1/ws` GC), **Zig `0.14.0`** (`-OReleaseSafe` in Gate 1 → `-OReleaseFast` in Gate 2), **C17 / C++20** (`ASan+UBSan` in Gate 1 → `-O3` in Gate 2), and **Rattle** (`rattle-proved` enforced in `strict`).
- **Differential Multi-Language Arena (`redforge arena`):** Benchmarks multiple languages head-to-head against the exact same immutable SHA-256 oracle, reporting Latency, Speedup, Peak RSS, Binary size, Safety guarantee, `blood profile` diagnostics, and isolated per-run AI **Tokenomics** (`prompt`, `completion`, `repair`, `speedup / 1k tokens`).
- **Gate 1.5 (12 Review-Derived Invariants) + Automated CodeRabbit Ingestion (`redforge ingest-reviews`):** Penalizes actionable compiler warnings (`-2 pts` each) and anti-DoS Peak RSS spikes (`>2.5×` baseline, `-25 pts`), ingests real GitHub / CodeRabbit PR review comments into SQLite (`verified_rules` & `dead_ends`, automatically anonymized) across 12 generalized systems-security categories, and reclaims stale build artifacts + orphaned Blood `v1/ws` stores automatically (`--keep-gens 2`).
- **Self-Hosted & Chained Dogfooding (5×):** KOVAL self-optimized [`corpus.rs`](crates/redforge-core/src/corpus.rs) (**-26.2%**), [`contract.rs`](crates/redforge-core/src/contract.rs) across 2 chained passes (**3.80×** in `v1.1.0` → another **3.11×** in `v1.2.0` beating `unsafe` SSE2), [`compiler.rs::count_compiler_warnings`](crates/redforge-core/src/compiler.rs) (**7.16×** in `v1.4.0`, beating C17 `-O3`), and [`review_ingest.rs::classify_review_comment`](crates/redforge-core/src/review_ingest.rs) across 3 chained generations (**7.93×** in `v1.5.0`, compact `u16` 4×-unrolled branchless Aho-Corasick DFA in `#![forbid(unsafe_code)]` Rust beating C17 `-O3`!).

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.png" alt="KOVAL v1.5.0 Multi-Language Pipeline Diagram" width="960" />
</div>

1. **Baseline & Cached Oracle Lock:** Compile the baseline kernel in any supported language, generate the deterministic + adversarial corpus (`standard|security|stress`), cache Gate 1/2 wires in shared `TempInputFile` descriptors, and lock the reference SHA-256 + baseline telemetry.
2. **Adaptive Beam Fan-Out (`P1..Pn`) or Arena (`redforge arena`):** Query target-scoped SQLite `verified_rules` and isolated `dead_ends` (including rules ingested from CodeRabbit/PR reviews via `redforge ingest-reviews`), track per-run & per-language tokens via `RunTokenTracker`, and chain each generation on top of the previous beam champions across `--explore rust,blood,zig,c`.
3. **Gate 0/1 (Parallel) + Two-Stage Safety + Gate 1.5:** Validate with the 36-token lexer-aware 256-bit `[u64; 4]` + 8B SWAR scanner (plus Blood `caps: [.Stdio]` compiler lock and stripped compiler secrets), compile via each language's `LanguageAdapter`, count warnings with the 7.16× dogfooded 32B SWAR scanner, and verify bit-exact SHA-256 inside `env_clear()` + `bwrap --clearenv` / `prlimit` under a zero-polling `Condvar` watchdog.
4. **Gate 2 + Real `blood profile` + Rolling GC + Export:** Benchmark bit-exact survivors sequentially on the optimized binary (re-verifying SHA-256!), capture GNU `time`, `perf stat`, and real Blood `v0.0.23` `blood profile --alloc --heap-live` diagnostics, reclaim artifacts + orphaned Blood `v1/ws` caches older than `gen - keep_gens`, and export the champion cleanly (even on `Ctrl+C` / UI `STOP`).

---

## Multi-Language Adapters & Two-Stage Safety

| Language | Backends | Gate 1 (`strict`) | Gate 2 (`strict`) | Safety Guarantee Label |
| :--- | :--- | :--- | :--- | :--- |
| **Rust** | `forge`, `llvm` | `RUSTFLAGS="-F unsafe-code"` + `env_clear()` | Same binary (`--release`) | `forbid(unsafe)` |
| **Blood (`v0.0.23`)** | `blood` | `caps: [.Stdio]` + `test_caps: []` + `blood check` + `build --release --lto=thin` | Same binary + `blood profile --alloc --heap-live` | `blood-caps[.Stdio]+check` |
| **Zig (`0.14.0`)** | `zig-safe`, `zig-fast` | `zig build-exe -OReleaseSafe` *(bounds & overflow traps)* | `zig build-exe -OReleaseFast -fstrip` *(re-checks SHA-256)* | `zig-ReleaseSafe->Fast` |
| **C (C17)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C-ASan+UBSan->O3` |
| **C++ (C++20)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C++-ASan+UBSan->O3` |
| **Rattle** *(Tier 2)* | `rattle-proved`, `rattle-unproved` | `rattle build` (`rattle-unproved` **blocked** in `strict`) | Same proved binary | `rattle-PROVED` |

---

## Modes, Security Profiles, Corpus & GC Controls

| Control | Flag / UI | Options | Behavior |
| :--- | :--- | :--- | :--- |
| **Exploration Languages** | `--explore` | `rust,blood,zig,c,cpp,rattle` | Comma-separated languages explored during evolution (defaults to available `rust,blood`). |
| **Optimization Mode** | `--persistent` | `false` *(default)* / `true` | Standard stops after `patience = 2` (`min_delta = 1.5`). **Persistent** raises `patience = 8`, lowers `min_delta = 0.25`, escalates temperature on stagnation, and runs up to `max(generations, 25)` rounds until convergence or `Ctrl+C` / UI `STOP`. |
| **Security Profile** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** enforces `-F unsafe-code`, Blood `caps: [.Stdio]`, `ASan+UBSan`, `ReleaseSafe`, `rattle-proved`, `env_clear()`, and 36-token lexer-aware ambient I/O/FFI checks. **`relaxed`** permits `unsafe`/SIMD/`rattle-unproved` while keeping 100% bit-exact Gate 1 SHA-256 and `env_clear()`. |
| **Target Output Language** | `--output-lang` | `auto` *(default)* / `rust` / `blood` / `zig` / `c` / `cpp` / `rattle` | Allows intermediate cross-language exploration, preserves `best_for_output_lang` across every generation, and exports the final verified champion in the requested language. |
| **Adversarial Corpus** | `--corpus-profile` | `standard` *(default)* / `security` / `stress` | Injects Unicode bidi/tags/C1, ANSI escapes, path/delimiter traps, sparse IDs (`10_000_000` / `u64::MAX`), and 32 KiB streaming probes. |
| **Review Ingestion** | `ingest-reviews` | `--file` / `--repo --pr` | Parses GitHub / CodeRabbit PR review comments into anonymized 12-category `verified_rules` & `dead_ends` in SQLite. |
| **Rolling Build & Blood GC** | `--keep-gens` / `clean` | `2` *(default)* / `0..N` | Automatically deletes candidate workspaces, `.shared_target` binaries, and orphaned Blood `v0.0.23` `v1/ws` stores older than `gen - keep_gens` without ever touching `baseline/` or original files. Run `redforge clean` anytime. |

---

## Native GPU UI (`redforge-ui`)

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="KOVAL v1.5.0 native Bayer-dithered UI" width="960" />
  <br />
  <sub><em><code>redforge-ui</code> (native <code>egui</code> app in <code>#![forbid(unsafe_code)]</code> Rust): Option F emblem, 6-toolchain status badges (<code>CARGO</code>, <code>FORGE</code>, <code>BLOOD</code>, <code>ZIG</code>, <code>C/C++</code>, <code>RATTLE</code>), Bayer-dithered liquid-blood beam lines (0 textures, 0 heap allocs/frame), <code>CORPUS: STD|SEC|STRESS</code>, <code>SEC: STRICT|RELAXED</code>, <code>OUT: AUTO|RUST|BLOOD|ZIG|C|C++|RATTLE</code>, <code>CLEAN</code>, <code>STOP</code>, Gate 1.5 alerts, real <code>blood profile</code> telemetry, and per-run AI token counters.</em></sub>
</div>

---

## Verified Benchmarks

### 1. Multi-Language Differential Arena — `kv_hash_kernel` (`strict` · `security` · 496 frames × 12)

All 6 compiled builds verified **bit-exact** (`SHA-256: 8947bd4462660cb5…`) on Linux x86\_64 (`Rust 1.100`, `Forge v0.2.3`, `Blood v0.0.23`, `Zig 0.14.0`, `Clang 18.1.3` / `GCC 13.3` ASan):

| ID | Language | Backend | Safety Guarantee | Gate 1 | Median | Speedup | Peak RSS | Binary | Score |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` | `rust` | `forge-native` *(baseline)* | `forbid(unsafe)` | `BIT-EXACT ✓` | `65.090 ms` | `1.03×` | `1,136 KB` | `349,792 B` | `+1.8` |
| `P2` | `rust` | `forge-llvm` *(baseline)* | `forbid(unsafe)` | `BIT-EXACT ✓` | `81.864 ms` | `0.82×` | `1,136 KB` | `331,848 B` | `-11.4` |
| `P3` | `blood` | `blood-0.0.23` | `blood-caps[.Stdio]+check` | `BIT-EXACT ✓` | `23.649 ms` | **2.85×** | `8,336 KB` | `116,792 B` | `-52.7` *(anti-DoS RSS)* |
| `P4` | `zig` | `zig-0.14.0-safe->fast` | `zig-ReleaseSafe->Fast` | `BIT-EXACT ✓` | `21.289 ms` | **3.16×** | **`128 KB`** | `21,168 B` | **`+78.1` (winner)** |
| `P5` | `c` | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | **`19.624 ms`** | **3.43×** | `512 KB` | **`14,576 B`** | **`+67.8`** |
| `P6` | `cpp` | `clang++-c++20-asan->O3` | `C++-ASan+UBSan->O3` | `BIT-EXACT ✓` | `23.957 ms` | **2.81×** | `1,664 KB` | `14,688 B` | `+28.7` |

### 2. Chained 3-Generation Self-Optimization — `review_ingest.rs::classify_review_comment` (`v1.5.0`)

Chained evolution where each generation builds on the previous champion against the locked Gen 0 oracle (**616 frames × 15**, `SHA-256: a46e52ada353dff0…`). Gate 2 immediately rejected a naive zero-alloc Gen 1 hypothesis (`780.61 ms`, 0.37× — slower than std's SIMD `str::contains`), guiding the beam to a **7.93×** compact `u16` 4×-unrolled branchless Aho-Corasick DFA that outperforms C17 `-O3`:

| Generation / Variant | Backend | Safety | Gate 1 | Median | Speedup | Peak RSS | Binary | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 0 Baseline** (`to_ascii_lowercase` + `contains`) | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `291.454 ms` | `1.00×` | `1,336 KB` | `356,256 B` | Oracle |
| **Gen 1 Hypothesis** *(naive byte loop)* | `forge-llvm` | `forbid(unsafe)` | `BIT-EXACT ✓` | `780.605 ms` | `0.37×` | `1,204 KB` | `332,112 B` | Rejected (`-88.2`) |
| **Gen 2** *(from Gen 0: `[u16; 256]` register)* | `forge-llvm` | `forbid(unsafe)` | `BIT-EXACT ✓` | `155.290 ms` | **1.88×** | `1,204 KB` | `335,352 B` | Promoted |
| **Gen 3a** *(from Gen 2: flat `u32` Aho-Corasick DFA)* | `forge-llvm` | `forbid(unsafe)` | `BIT-EXACT ✓` | `40.502 ms` | **7.20×** | `1,588 KB` | `337,944 B` | Promoted |
| **C17 Reference** *(flat `u16` Aho-Corasick DFA)* | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | `40.999 ms` | **7.11×** | `768 KB` | **`18,736 B`** | Competitor |
| **Gen 3b (Forge)** *(compact `u16` 4×-unrolled DFA)* | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `38.315 ms` | **7.61×** | `1,204 KB` | `357,528 B` | Beats C17 |
| **Gen 3b (LLVM — integrated)** *(compact `u16` 4×-unrolled DFA)* | `forge-llvm` | `forbid(unsafe)` | `BIT-EXACT ✓` | **`36.764 ms`** | **7.93×** | `1,204 KB` | `337,800 B` | **Champion** |

### 3. Cumulative Core Dogfooding History (`redforge-core`)

| Internal Hot Path | SHA-256 Verified | Profile | Baseline → Champion |
| :--- | :---: | :--- | :---: |
| [`corpus.rs`](crates/redforge-core/src/corpus.rs) (stack decimal + zero-copy slicing, `v1.0.4`) | `ad87e29c1dcc…` ✓ | `strict` | `32.02 ms → 23.65 ms` (**-26.2%**) |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 1 (`[u16; 256]` dispatch + byte JSON, `v1.1.0`) | `7b1d1f9e7e9f…` ✓ | `strict` | `57.77 ms → 15.14 ms` (**3.80×**) |
| [`contract.rs`](crates/redforge-core/src/contract.rs) Pass 2 (`[u64; 4]` decoder + 8B SWAR vs SSE2, `v1.2.0`) | `e93944fdc1a4…` ✓ | `strict` | `96.09 ms → 30.86 ms` (**3.11×**, beats `unsafe` SSE2) |
| [`compiler.rs`](crates/redforge-core/src/compiler.rs) (32B SWAR anchor-jump via 6-way Arena, `v1.4.0`) | `acef73d1cd5b…` ✓ | `strict` | `127.31 ms → 17.79 ms` (**7.16×**, beats C17 `-O3`) |
| [`review_ingest.rs`](crates/redforge-core/src/review_ingest.rs) (3-gen chained compact `u16` Aho-Corasick DFA, `v1.5.0`) | `a46e52ada353…` ✓ | `strict` | **`291.45 ms → 36.76 ms` (7.93×, beats C17 `-O3`)** |

---

## Quickstart

```bash
# 1. Run unit + multi-language & security E2E integration tests (38/38)
cargo test --workspace

# 2. Check detected toolchains (Rust, Forge, Blood v0.0.23, Zig, Clang/GCC, Rattle, GNU time, perf)
cargo run --release -p redforge-cli -- doctor

# 3. Run the 6-way Multi-Language Differential Arena (Rust Forge/LLVM · Blood v0.0.23 · Zig · C · C++)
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

# 5. Ingest PR / CodeRabbit review comments into SQLite memory (anonymized by default)
cargo run --release -p redforge-cli -- ingest-reviews \
  --file pr_reviews.json \
  --target my_kernel \
  --db redforge_memory.db

# 6. Gate 2.5: automated compiler flag & 2-stage PGO sweep (re-verifies SHA-256 on every permutation)
cargo run --release -p redforge-cli -- sweep \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_gate25 \
  --corpus-profile security \
  --report-md gate25_sweep.md

# 7. Evaluate any single candidate (.rs, .blood, .zig, .c, .cpp, .rtl) bit-exact
cargo run --release -p redforge-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/blood_candidate/src/main.blood \
  --security-profile strict

# 8. Reclaim build artifacts & orphaned Blood v1/ws stores safely
cargo run --release -p redforge-cli -- clean --workdir .redforge_tmp --keep-shared-cache

# 9. Launch native egui GPU interface
cargo run --release -p redforge-ui
```

---

## MCP Server & AI Agents

KOVAL exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation, lexer-aware pre-compile validation, secret-isolated execution, Gate 2.5 PGO sweeps, and multi-language schema discovery:

```bash
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
```

- **MCP Tools (9):** `redforge_doctor`, `redforge_evaluate_candidate`, `redforge_run_evolve`, `redforge_run_arena`, `redforge_gate25_sweep`, `redforge_record_rule`, `redforge_ingest_reviews`, `redforge_query_memory`, `redforge_clean_workspace`.
- **Agent Contract:** Read [`AGENTS.md`](AGENTS.md) for the verified multi-language rules (`Rust`, `Blood v0.0.23` with `caps: [.Stdio]`, `Zig 0.14`, `C17/C++20 ASan+UBSan`, `Rattle`, 12-category Gate 1.5 invariants, Gate 2.5 PGO sweep, branchless digital-logic/SWAR patterns, and framed ABI [`contracts/abi_spec.md`](contracts/abi_spec.md)).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Rust (+ `llvm-tools` for real 2-stage PGO), Forge `v0.2.3`, Blood `v0.0.23`, Zig `0.14.0`, Clang, GCC, and Bubblewrap, runs all 39 workspace tests, executes the 6-way strict `redforge arena`, runs Gate 2.5 `redforge sweep`, runs `evolve` + `clean`, and uploads `arena_report.{md,json}`, `gate25_sweep.{md,json}`, `redforge_report.json`, `redforge_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Forge + Blood `v0.0.23` + Zig `0.14.0` + Clang/GCC + Bubblewrap automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to run `redforge arena` and `redforge evolve` on `cyuxSz/KOVAL`.

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the **[MIT License](LICENSE)**.
