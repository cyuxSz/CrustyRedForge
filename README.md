<div align="center">

<img src="docs/assets/logo.png" alt="KOVAL logo" width="180" />

# KOVAL

**Evolutionary multi-language superoptimization engine & differential Arena — built for systems engineers and AI agents.**

Explore `P1..Pn` candidate implementations in parallel, enforce **bit-for-bit SHA-256 equivalence + two-stage safety & capability isolation**,<br />
and benchmark latency, Peak RSS, binary size, hardware/Blood profiles, and AI token economics across systems languages.

[![CI](https://img.shields.io/github/actions/workflow/status/cyuxSz/KOVAL/evolve.yml?branch=main&style=flat-square&label=CI%20evolve-linux&color=22c55e)](https://github.com/cyuxSz/KOVAL/actions/workflows/evolve.yml)
[![Release](https://img.shields.io/badge/release-v1.6.0-dc2626?style=flat-square)](https://github.com/cyuxSz/KOVAL/releases/tag/v1.6.0)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-111318?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Blood](https://img.shields.io/badge/Blood-v0.0.24-b91c1c?style=flat-square)](https://github.com/anomalyco/blood/releases/tag/v0.0.24)
[![Zig](https://img.shields.io/badge/Zig-0.14.0-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org/)
[![Forge](https://img.shields.io/badge/Forge-v0.2.4-1f2937?style=flat-square)](https://github.com/0xtlt/forge)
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

<img src="docs/assets/banner.png" alt="KOVAL — Evolutionary Multi-Language Superoptimizer, Arena & Gate 2.5 PGO" width="960" />

</div>

---

## Why KOVAL (Instead of Plain AI Alone)?

An LLM alone is a great hypothesis generator, but a poor judge: it guesses performance, misses subtle edge cases, wastes tokens on broken builds, and forgets failed attempts between sessions. **KOVAL** closes the loop with deterministic bit-exact verification, capability & environment isolation, automated PR/CodeRabbit review learning, and real hardware + token telemetry:

- **Immutable Bit-Exact Oracle (Gate 1) + Environment Filtering:** Compiles your baseline kernel under the framed binary ABI ([`contracts/abi_spec.md`](contracts/abi_spec.md)) and locks a SHA-256 digest across deterministic boundary, property-based, mutational fuzzing, and adversarial probes (`--corpus-profile standard|security|stress`). Candidate runs start with a cleared environment. Compilers remove sensitive environment variables. A mismatch can be shrunk locally, and repairs preserve `(id, language, backend)`.
- **Pluggable `LanguageAdapter` + Compiler-Enforced Sandboxing:** Explores across **Rust** (`Forge` native & `LLVM` with `-F unsafe-code`), **Blood `v0.0.24`** (`package.blood` locked to `caps: [.Stdio]` + `test_caps: []`, `blood check`, real `blood profile --alloc --heap-live`, and workspace-scoped `BLOOD_CACHE_DIR` with automatic orphan `v1/ws` GC), **Zig `0.14.0`** (`-OReleaseSafe` in Gate 1 → `-OReleaseFast` in Gate 2), **C17 / C++20** (`ASan+UBSan` in Gate 1 → `-O3` in Gate 2), **Go** (standard library only, without `cgo` or `unsafe`), and **Rattle** (`rattle-proved` enforced in `strict`). An experimental module compares **JavaScript** functions that stay readable JavaScript (`koval js`).
- **Differential Multi-Language Arena (`koval arena`):** Benchmarks multiple languages head-to-head against the exact same immutable SHA-256 oracle, reporting Latency, Speedup, Peak RSS, Binary size, Safety guarantee, `blood profile` diagnostics, and isolated per-run AI **Tokenomics** (`prompt`, `completion`, `repair`, `speedup / 1k tokens`).
- **Duels and Margins of Error:** A finalist only wins if it beats the original in turns, on inputs the search never saw, and the whole 95% interval is above the noise. Otherwise the original stays.
- **A Candidate Sees Only What It Needs:** Inside `bwrap` a run gets the system libraries, its own program and its input. Home folders, the project and `/etc` are not there, and there is no network. `blood profile` works on a private copy of the package under the same rules.
- **Gate 1.5 (12 Review-Derived Invariants) + Automated CodeRabbit Ingestion (`koval ingest-reviews`):** Penalizes actionable compiler warnings (`-2 pts` each) and anti-DoS Peak RSS spikes (`>2.5×` baseline, `-25 pts`), ingests real GitHub / CodeRabbit PR review comments into SQLite as anonymized hints and dead ends across 12 generalized systems-security categories, and reclaims stale build artifacts + orphaned Blood `v1/ws` stores automatically (`--keep-gens 2`).
- **Self-Hosted & Chained Dogfooding (5×):** KOVAL self-optimized [`corpus.rs`](crates/koval-core/src/corpus.rs) (**-26.2%**), [`contract.rs`](crates/koval-core/src/contract.rs) across 2 chained passes (**3.80×** in `v1.1.0` → another **3.11×** in `v1.2.0` beating `unsafe` SSE2), [`compiler.rs::count_compiler_warnings`](crates/koval-core/src/compiler.rs) (**7.16×** in `v1.4.0`, beating C17 `-O3`), and [`review_ingest.rs::classify_review_comment`](crates/koval-evolve/src/review_ingest.rs) across 3 chained generations (**7.93×** in `v1.5.0`, compact `u16` 4×-unrolled branchless Aho-Corasick DFA in `#![forbid(unsafe_code)]` Rust beating C17 `-O3`!).

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.png" alt="KOVAL Multi-Language Pipeline Diagram" width="960" />
</div>

1. **Baseline & Cached Oracle Lock:** Compile the baseline kernel in any supported language, generate the deterministic + adversarial corpus (`standard|security|stress`), cache Gate 1/2 wires in shared `TempInputFile` descriptors, and lock the reference SHA-256 + baseline telemetry.
2. **Adaptive Beam Fan-Out (`P1..Pn`) or Arena (`koval arena`):** Query target-scoped rules verified by a duel and isolated `dead_ends`, track per-run & per-language tokens via `RunTokenTracker`, and chain each generation on top of the previous beam champions across `--explore rust,blood,zig,c,go`.
3. **Gate 0/1 (Parallel) + Two-Stage Safety + Gate 1.5:** Validate with the 36-token lexer-aware 256-bit `[u64; 4]` + 8B SWAR scanner (plus Blood `caps: [.Stdio]` compiler lock and stripped compiler secrets), compile via each language's `LanguageAdapter`, count warnings with the 7.16× dogfooded 32B SWAR scanner, and verify bit-exact SHA-256 under a `Condvar` watchdog and the available isolation reported by `doctor`.
4. **Gate 2 + Real `blood profile` + Rolling GC + Export:** Benchmark bit-exact survivors sequentially on the optimized binary (re-verifying SHA-256!), capture GNU `time`, `perf stat`, and real Blood `v0.0.24` `blood profile --alloc --heap-live` diagnostics, reclaim artifacts + orphaned Blood `v1/ws` caches older than `gen - keep_gens`, and export the champion cleanly (even on `Ctrl+C` / UI `STOP`).

---

## Multi-Language Adapters & Two-Stage Safety

| Language | Backends | Gate 1 (`strict`) | Gate 2 (`strict`) | Safety Guarantee Label |
| :--- | :--- | :--- | :--- | :--- |
| **Rust** | `forge`, `llvm` | `RUSTFLAGS="-F unsafe-code"` + `env_clear()` | Same binary (`--release`) | `forbid(unsafe)` |
| **Blood (`v0.0.24`)** | `blood` | `caps: [.Stdio]` + `test_caps: []` + `blood check` + `build --release --lto=thin` | Same binary + `blood profile --alloc --heap-live` | `blood-caps[.Stdio]+check` |
| **Zig (`0.14.0`)** | `zig-safe`, `zig-fast` | `zig build-exe -OReleaseSafe` *(bounds & overflow traps)* | `zig build-exe -OReleaseFast -fstrip` *(re-checks SHA-256)* | `zig-ReleaseSafe->Fast` |
| **C (C17)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C-ASan+UBSan->O3` |
| **C++ (C++20)** | `clang`, `gcc` | `-O1 -g -Wall -Wextra -fsanitize=address,undefined` | `-O3 -DNDEBUG -s` *(re-checks SHA-256)* | `C++-ASan+UBSan->O3` |
| **Go** | `go` | Standard library only, no `cgo`, `unsafe` or `go:linkname` | Same binary | `go-memory-safe` |
| **Rattle** *(Tier 2)* | `rattle-proved`, `rattle-unproved` | `rattle build` (`rattle-unproved` **blocked** in `strict`) | Same proved binary | `rattle-PROVED` |

---

## Modes, Security Profiles, Corpus & GC Controls

| Control | Flag / UI | Options | Behavior |
| :--- | :--- | :--- | :--- |
| **Exploration Languages** | `--explore` | `rust,blood,zig,c,cpp,go,rattle` | Comma-separated languages explored during evolution (defaults to available `rust,blood`). |
| **Optimization Mode** | `--persistent` | `false` *(default)* / `true` | Standard stops after `patience = 2` (`min_delta = 1.5`). **Persistent** raises `patience = 8`, lowers `min_delta = 0.25`, escalates temperature on stagnation, and runs up to `max(generations, 25)` rounds until convergence or `Ctrl+C` / UI `STOP`. |
| **Security Profile** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** enforces `-F unsafe-code`, Blood `caps: [.Stdio]`, `ASan+UBSan`, `ReleaseSafe`, `rattle-proved`, `env_clear()`, and 36-token lexer-aware ambient I/O/FFI checks. **`relaxed`** permits `unsafe`/SIMD/`rattle-unproved` while keeping 100% bit-exact Gate 1 SHA-256 and `env_clear()`. |
| **Target Output Language** | `--output-lang` | `auto` *(default)* / `rust` / `blood` / `zig` / `c` / `cpp` / `go` / `rattle` | Allows intermediate cross-language exploration, preserves `best_for_output_lang` across every generation, and exports the final verified champion in the requested language. |
| **Adversarial Corpus** | `--corpus-profile` | `standard` *(default)* / `security` / `stress` | Injects Unicode bidi/tags/C1, ANSI escapes, path/delimiter traps, sparse IDs (`10_000_000` / `u64::MAX`), and 32 KiB streaming probes. |
| **Review Ingestion** | `ingest-reviews` | `--file` / `--repo --pr` | Parses GitHub / CodeRabbit PR review comments into anonymized hints and `dead_ends` across 12 categories in SQLite. |
| **Rolling Build & Blood GC** | `--keep-gens` / `clean` | `2` *(default)* / `0..N` | Rolling collection keeps the baseline. Explicit `clean` removes temporary builds including `baseline`, `candidate` and `g25_*` only in marked workspaces or default temporary directories. |

---

## Native GPU UI (`koval-ui`)

<div align="center">
  <img src="docs/assets/ui-preview.png" alt="KOVAL native Bayer-dithered UI" width="960" />
  <br />
  <sub><em><code>koval-ui</code> (native <code>egui</code> app in <code>#![forbid(unsafe_code)]</code> Rust): Option F emblem, a badge per compiler, an arena tab that draws the margin of error of every duel, a tab with the state of each compiler, Bayer-dithered liquid-blood beam lines (0 textures, 0 heap allocs/frame), <code>CORPUS: STD|SEC|STRESS</code>, <code>SEC: STRICT|RELAXED</code>, <code>OUT</code> for the final language, <code>CLEAN</code>, <code>STOP</code>, Gate 1.5 alerts, real <code>blood profile</code> telemetry, and per-run AI token counters.</em></sub>
</div>

---

## Verified Benchmarks

### 1. Multi-Language Differential Arena — `kv_hash_kernel` (`strict` · `security` · 496 frames × 6)

Measured with `koval arena` on 2026-12-27 in a Kaggle container (Linux x86\_64), from [`arena.json`](docs/readme/arena.json). That container does not allow `bwrap`, so only `prlimit` applied. Every build is **bit-exact**. Each speedup is a duel in turns on inputs the search never saw, with its 95% interval:

<!-- arena table: generated, see readme_figures.rs -->
| ID | Language | Compiler | Median | Speedup [95%] | Without startup | Peak RSS | Binary |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| — | `rust` | *the original* | `28.020 ms` | — | — | `2,340 KB` | `349,736 B` |
| `P1` | `rust` | `forge-native` | `28.198 ms` | `1.00x [0.98, 1.01]` tie | — | `2,256 KB` | `349,736 B` |
| `P2` | `rust` | `forge-llvm` | `30.310 ms` | `0.93x [0.92, 0.94]` | `0.92x` | `2,424 KB` | `331,696 B` |
| `P3` | `blood` | `blood-0.0.24` | `8.479 ms` | `3.32x [3.27, 3.36]` | `3.90x` | `1,872 KB` | `117,744 B` |
| `P4` | `zig` | `zig-0.14.0-safe->fast` | `9.281 ms` | **`3.04x [2.96, 3.10]` winner** | `3.24x` | `360 KB` | `21,168 B` |
| `P5` | `c` | `clang-c17-asan->O3` | `8.658 ms` | `3.24x [3.21, 3.31]` | `3.75x` | `1,508 KB` | `14,576 B` |
| `P6` | `cpp` | `clang++-c++20-asan->O3` | `9.819 ms` | `2.84x [2.81, 2.87]` | `3.57x` | `4,044 KB` | `14,688 B` |
| `P7` | `go` | `go-1.27.5` | `11.840 ms` | `2.58x [2.34, 2.71]` | `3.09x` | `1,908 KB` | `1,335,456 B` |

`strict` · `security` · `496` × 6 · SHA-256 `d1f04b5dff0f87b7…` · `prlimit`
<!-- end of arena table -->

The time of the whole process decides a duel. "Without startup" removes the time a process takes to begin, so it says more about the code. The winner has the best score, which also counts memory and binary size, so it is not always the fastest.

Results depend on the machine: on a GitHub-hosted runner on 2026-12-26, inside `bwrap`, Zig, C and Blood were about twice as fast as the original. [`evolve.yml`](.github/workflows/evolve.yml) measures the same entries on every run and keeps its report. A test checks that this table matches the report it came from.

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

### 3. Cumulative Core Dogfooding History

Tables 2 and 3 were measured when each version was released, on one machine and before duels existed, so they carry no margin of error.

| Internal Hot Path | SHA-256 Verified | Profile | Baseline → Champion |
| :--- | :---: | :--- | :---: |
| [`corpus.rs`](crates/koval-core/src/corpus.rs) (stack decimal + zero-copy slicing, `v1.0.4`) | `ad87e29c1dcc…` ✓ | `strict` | `32.02 ms → 23.65 ms` (**-26.2%**) |
| [`contract.rs`](crates/koval-core/src/contract.rs) Pass 1 (`[u16; 256]` dispatch + byte JSON, `v1.1.0`) | `7b1d1f9e7e9f…` ✓ | `strict` | `57.77 ms → 15.14 ms` (**3.80×**) |
| [`contract.rs`](crates/koval-core/src/contract.rs) Pass 2 (`[u64; 4]` decoder + 8B SWAR vs SSE2, `v1.2.0`) | `e93944fdc1a4…` ✓ | `strict` | `96.09 ms → 30.86 ms` (**3.11×**, beats `unsafe` SSE2) |
| [`compiler.rs`](crates/koval-core/src/compiler.rs) (32B SWAR anchor-jump via 6-way Arena, `v1.4.0`) | `acef73d1cd5b…` ✓ | `strict` | `127.31 ms → 17.79 ms` (**7.16×**, beats C17 `-O3`) |
| [`review_ingest.rs`](crates/koval-evolve/src/review_ingest.rs) (3-gen chained compact `u16` Aho-Corasick DFA, `v1.5.0`) | `a46e52ada353…` ✓ | `strict` | **`291.45 ms → 36.76 ms` (7.93×, beats C17 `-O3`)** |

---

## Quickstart

Model generation requires a nonblank `KOVAL_API_KEY`. To run offline, pass `--dry-run` (the default in MCP, where `dry_run: false` calls the model), provide a JSON batch with `--candidates-file`, or supply arena entries with `--entry`. An explicit dry run selects built-in examples even if a batch file is also supplied. The evolution example below uses built-in candidates. To generate new ones, set the key and remove `--dry-run`.

### Running untrusted candidates

The source filters catch known patterns. **Bubblewrap provides the runtime boundary** on Linux. Install it with `sudo apt install bubblewrap` on Debian or Ubuntu and check `koval doctor` for `bwrap` or `bwrap+prlimit`. Compilers run on the host. Use a dedicated machine or VM for untrusted source.

In strict mode, model proposals, JSON batches and MCP `candidate_code` require working bubblewrap. Only for code you trust, pass `--allow-unsandboxed` to `arena` or `evolve`, or set `allow_unsandboxed: true` in MCP. Without isolation, candidates can reach your files and network. Explicit `--entry` and `--candidate` files and built-in dry runs still work with a warning. Model repairs of explicit entries require the same isolation or opt-in. MCP returns `sandbox` and `sandbox_warning` with every measurement.

C and C++ accept only listed standard angle-bracket headers. Use `fread` and `fwrite` on standard streams. Zig uses `std.io` instead of `std.posix`. Rust macros cannot construct paths, invocations or attributes from variables. All three filters reject known checks for build settings.

Builds and profile merges have 120 seconds and 1 MiB per output stream. Linux `prlimit`, when available, caps data and individual files at 4 GiB. Unix supervision stops whole job groups. Repair feedback contains failure class, exit code or the first differing byte offset and lengths. Compiler diagnostics are redacted and capped at 4 KiB. Treat local candidate output as untrusted.

Use a dedicated work directory. The CLI and MCP check for `.koval-workspace` before cleaning, except in `.koval_tmp` and `.koval_*_tmp`.

Use `--corpus-dir PATH` (MCP `corpus_dir`) to add examples to evaluation, evolution, the arena or the compiler sweep. Each file supplies one frame. Scaled runs include small variations of those examples.

```bash
# 1. Run unit + multi-language & security E2E integration tests
cargo test --workspace

# 2. See which languages are ready, and install the missing ones after a yes (SHA-256 checked)
cargo run --release -p koval-cli -- modules
cargo run --release -p koval-cli -- setup blood zig go

# 3. Run the 6-way Multi-Language Differential Arena (Rust Forge/LLVM · Blood v0.0.24 · Zig · C · C++)
cargo run --release -p koval-cli -- arena \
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

# 4. Run offline evolution with example candidates and export the Rust champion
cargo run --release -p koval-cli -- evolve \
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
cargo run --release -p koval-cli -- ingest-reviews \
  --file pr_reviews.json \
  --target my_kernel

# 6. Gate 2.5: automated compiler flag & 2-stage PGO sweep (re-verifies SHA-256 on every permutation)
cargo run --release -p koval-cli -- sweep \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_gate25 \
  --corpus-profile security \
  --report-md gate25_sweep.md

# 7. Evaluate any single candidate (.rs, .blood, .zig, .c, .cpp, .rtl) bit-exact
cargo run --release -p koval-cli -- evaluate \
  --baseline examples/kernels/rust_baseline/src/main.rs \
  --candidate examples/kernels/blood_candidate/src/main.blood \
  --security-profile strict

# 8. Compare two builds of any program with its own arguments and files
cargo run --release -p koval-cli -- program \
  --before old/app --after new/app \
  --files example/ --output result.txt --startup-arg=--version \
  --goal memory --min-gain 30 --max-slower 5 \
  -- --input example.txt

# 9. Save what a program needs today, then fail in CI when a new build needs more
cargo run --release -p koval-cli -- budget --program target/release/app --files example/ --save -- --input example.txt
cargo run --release -p koval-cli -- budget --program target/release/app --files example/ -- --input example.txt

# 10. Find which functions are worth improving
cargo run --release -p koval-cli -- hotspots --program target/release/app --files example/ -- --input example.txt

# 11. Reclaim build artifacts & orphaned Blood v1/ws stores safely
cargo run --release -p koval-cli -- clean --workdir .koval_tmp --keep-shared-cache

# 12. Launch native egui GPU interface
cargo run --release -p koval-ui
```

`evaluate` and `program` print a short summary. Add `--json` for the full result.

`program` runs both builds as they are, without the sandbox, so only use it with programs you trust. They get a clean environment (`--pass-env NAME` adds a variable) and a new copy of `--files` on every run. Only the exit code, what they print to standard output and the files named with `--output` are compared. What a program leaves running is ended after each run on Linux unless it started a session of its own, and never on Windows. Peak memory is that of the largest process on Linux and that of the program itself on Windows.

By default every byte has to be the same. For pictures (PNG, PPM and PGM), `--picture-max 2 --picture-average 0.1` accepts colors up to 2 levels of 255 away and 0.1 on average, and shows how far apart they really were. `--picture-max 0` accepts only another compression of the same pixels. The size, the kind of color, the gamma and the color profile always have to match.

`budget` keeps its mark in `koval-mark.json`. By default a build may be 1% larger and use 5% more memory, and memory only counts when the middle run is above every old one and beyond the noise. Saving again keeps the first mark, and every check compares with both, so small increases cannot add up unnoticed; `--save --restart` accepts them. Time is shown, but it depends on the machine and only counts with `--max-slower`.

`hotspots` counts instructions and heap with Valgrind on Linux, and reads the size of each function with `nm`. The program needs its symbols. It counts work, not time spent waiting. Each run under Valgrind may take 10 minutes unless `--valgrind-timeout-ms` says otherwise. When the program starts others, it shows the largest one and says how many it left out.

`--goal` also works in `evolve`, `arena`, `evaluate` and `sweep`. With `speed`, `memory` or `size`, the other two may get at most 10% worse unless `--max-slower`, `--max-more-memory` or `--max-larger` say otherwise. No limit in time below 2% can be proven, so that is the smallest one that counts. Changes in memory below 5%, or below 256 KB in a small program, count as noise.

---

## MCP Server & AI Agents

KOVAL exposes a strict **JSON-RPC 2.0 MCP** server over `stdin`/`stdout` with cached `BaselineOracle` evaluation, lexer-aware pre-compile validation, reported runtime isolation, Gate 2.5 PGO sweeps, and multi-language schema discovery:

```bash
cargo run --release -p koval-cli -- mcp
```

- **MCP Tools (15):** `koval_doctor`, `koval_compare_programs`, `koval_budget`, `koval_hotspots`, `koval_evaluate_candidate`, `koval_run_evolve`, `koval_run_arena`, `koval_gate25_sweep`, `koval_record_rule`, `koval_ingest_reviews`, `koval_query_memory`, `koval_clean_workspace`, `koval_modules`, `koval_setup` (shows the plan first and installs only what was shown and confirmed), `koval_compare_javascript`.
- **Agent Contract:** Read [`AGENTS.md`](AGENTS.md) for the verified multi-language rules (`Rust`, `Blood v0.0.24` with `caps: [.Stdio]`, `Zig 0.14`, `C17/C++20 ASan+UBSan`, `Rattle`, 12-category Gate 1.5 invariants, Gate 2.5 PGO sweep, branchless digital-logic/SWAR patterns, and framed ABI [`contracts/abi_spec.md`](contracts/abi_spec.md)).

### Cloud & Devcontainers

- **GitHub Actions CI:** [`.github/workflows/evolve.yml`](.github/workflows/evolve.yml) installs Rust (+ `llvm-tools` for real 2-stage PGO), Forge `v0.2.4`, Blood `v0.0.24`, Zig `0.14.0`, Clang, GCC, and Bubblewrap, runs every workspace test, executes the 6-way strict `koval arena`, runs Gate 2.5 `koval sweep`, runs `evolve` + `clean`, and uploads `arena_report.{md,json}`, `gate25_sweep.{md,json}`, `koval_report.json`, `koval_memory.db`, and `exported_champion.rs`.
- **GitHub Codespaces:** [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) provisions Ubuntu 24.04 + Rust + Forge + Blood `v0.0.24` + Zig `0.14.0` + Clang/GCC + Bubblewrap automatically.
- **Kaggle Linux Runner:** [`cloud/kaggle_runner.ipynb`](cloud/kaggle_runner.ipynb) ready to run `koval arena` and `koval evolve` on `cyuxSz/KOVAL`.

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the **[MIT License](LICENSE)**.
