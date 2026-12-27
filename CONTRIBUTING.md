# Contributing to KOVAL

Thanks for helping make **KOVAL** faster, safer, and easier to use for both humans and AI agents!

## Core Principles

1. **Zero `unsafe` in engine crates:** All workspace crates (`koval-core`, `koval-cli`, `koval-ui`) enforce `#![forbid(unsafe_code)]`.
2. **Bit-for-bit correctness first:** Any optimization to the engine or example kernels must preserve byte-identical SHA-256 output on Gate 1.
3. **Clean CI before PR:** Please run all three checks locally:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
4. **No secrets or local databases:** Never commit `.db`, `.env`, API keys, or `.koval_tmp` directories.

## Ways to Contribute

- **New generic benchmark kernels** under `examples/kernels/` implementing [`contracts/abi_spec.md`](contracts/abi_spec.md).
- **Hardware profiler adapters** (macOS `dtrace`/Instruments, Windows ETW, GPU counters).
- **Blood `v0.0.24` & Forge integrations** and `AGENTS.md` syntax improvements.
- **Translations** under `docs/readme/` (`README_es.md`, `README_pt-BR.md`, `README_zh.md`, `README_ja.md`, etc.).

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
