# Blood v0.0.22 + Forge v0.1.10 Integration Reference

## Blood (`anomalyco/blood` v0.0.22)
- Install (Linux/macOS):
  ```bash
  curl -fsSLO https://github.com/anomalyco/blood/raw/v0.0.22/tools/install/install.sh
  sh install.sh --version 0.0.22
  ```
- Key commands used by REDFORGE:
  - `blood check` — ~0.2s incremental type/ownership/effect verification (Gate 0).
  - `blood build --release --lto=thin` — native release binary.
  - `blood test` — seeded `std.Tape` property tests.
  - `blood profile` — PMU profiler for allocations & hot functions (ingested by `profiler.rs`).
  - `@budget` — compiler-enforced allocation/cost annotations (warnings parsed from diagnostics).
  - `blood guide` — built-in documentation for LLM/agent syntax alignment.
- Note: Always run `blood guide std` in Linux/Codespaces to verify exact `v0.0.22` `std.io` APIs when porting kernels.

## Forge (`0xtlt/forge`)
- Install (Linux/macOS):
  ```bash
  curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
  ```
- Key commands used by REDFORGE:
  - `forge build --release` — native Rust backend (0 MB `libLLVM`), uses `~/.forge/store` BLAKE3 CoW cache.
  - `forge build --release --llvm` — cross-check same Rust code on LLVM backend.
  - `forge size` — binary section size inspection.
  - Env: `FORGE_STORE_INCREMENTAL=1`.
