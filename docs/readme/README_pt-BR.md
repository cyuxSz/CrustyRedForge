<div align="center">

<img src="../assets/logo.png" alt="KOVAL logo: a hammer striking an anvil inside a blue hexagon" width="256" />

<img src="../assets/banner.png" alt="KOVAL. Faster code in any language. Same output, bit for bit. Less power, same work." width="960" />

# KOVAL

**Motor evolutivo multi-linguagem (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) de superotimização e Arena diferencial — para engenheiros de sistemas e agentes de IA.**

Explore candidatos `P1..Pn` em paralelo, garanta **equivalência bit-a-bit via SHA-256 + segurança em 2 fases**,<br />
e compare latência, Peak RSS, tamanho binário e custo de tokens de IA entre linguagens de sistemas.

<sub>[English](../../README.md) · [Español](README_es.md) · **Português (Brasil)** · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

</div>

---

## Como funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Pipeline multi-linguagem do KOVAL v1.5.0" width="960" />
</div>

- **Oráculo imutável bit-a-bit (Gate 1) + isolamento `env_clear()`:** compila o kernel base sob o ABI binário ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) e trava o SHA-256 com `env_clear()` + `bwrap --clearenv` e corpus adversarial (`--corpus-profile standard|security|stress`).
- **`LanguageAdapter` + Segurança em 2 Fases:** **Rust** (`Forge`/`LLVM`, `-F unsafe-code`), **Blood `v0.0.23`** (`caps: [.Stdio]`, `blood profile --alloc --heap-live`, GC de `v1/ws`), **Zig `0.14.0`** (`ReleaseSafe → ReleaseFast`), **C17 / C++20** (`ASan+UBSan → -O3`) e **Rattle** (`rattle-proved` em `strict`), com dogfooding encadeado de **7,93×** em `review_ingest.rs` e **7,16×** em `compiler.rs` (superando C17 `-O3` em Rust seguro).
- **Arena Multi-Linguagem & Ingestão de Reviews (`redforge arena` / `ingest-reviews`):** compara linguagens contra o mesmo oráculo SHA-256 e aprende automaticamente de revisões CodeRabbit/PR em SQLite anonimizado.
- **Servidor MCP (8 ferramentas) e UI nativa:** `redforge mcp` (inclui `redforge_ingest_reviews`, `redforge_run_arena` e `redforge_clean_workspace`) e `redforge-ui` (`egui`).

## Início rápido

```bash
cargo test --workspace
cargo run --release -p redforge-cli -- doctor
cargo run --release -p redforge-cli -- arena \
  --target examples/kernels/rust_baseline/src/main.rs \
  --entry rust:forge:examples/kernels/rust_baseline/src/main.rs \
  --entry blood:blood:examples/kernels/blood_candidate/src/main.blood \
  --entry zig:zig-fast:examples/kernels/zig_candidate/src/main.zig \
  --entry c:clang:examples/kernels/c_candidate/src/main.c \
  --security-profile strict --corpus-profile security
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --explore rust,blood,zig,c --output-lang rust --security-profile strict --keep-gens 2 --dry-run
cargo run --release -p redforge-ui
```

Licenciado sob a **[Licença MIT](../../LICENSE)**. Contribuições em [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
