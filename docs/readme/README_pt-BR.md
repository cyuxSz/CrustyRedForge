<div align="center">

<img src="../assets/logo.png" alt="Logo CrustyRedForge" width="180" />

# CrustyRedForge

**Motor evolutivo de superotimização `Rust ⇄ Blood` — feito para engenheiros de sistemas e agentes de IA.**

Explore candidatos `P1..Pn` em paralelo, garanta **equivalência bit-a-bit via SHA-256**,<br />
e reduza latência, Peak RSS e tamanho binário com perfis de segurança e linguagem de saída configuráveis.

<sub>[English](../../README.md) · [Español](README_es.md) · **Português (Brasil)** · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge Banner" width="960" />

</div>

---

## Como funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Pipeline evolutivo do CrustyRedForge v1.1.0" width="960" />
</div>

- **Oráculo imutável bit-a-bit (Gate 1):** compila o kernel base sob o ABI binário ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) e trava o SHA-256 em 492 frames determinísticos e de *fuzzing*. Divergências disparam **delta-debugging** e turnos de **auto-reparo**.
- **Ping-pong `Rust ⇄ Blood` (`P1..Pn`):** explora variantes em **Blood `v0.0.22`** e **Rust** (**Forge nativo** vs **LLVM**) com memória evolutiva persistente em **SQLite**.
- **Modos e flags:** `--persistent` (otimização contínua até convergência ou `Ctrl+C`), `--security-profile strict|relaxed` (`strict` impõe `#![forbid(unsafe_code)]`; `relaxed` libera `unsafe`/SIMD mantendo Gate 1 bit-exato) e `--output-lang auto|rust|blood`.
- **Servidor MCP e UI nativa:** `redforge mcp` (JSON-RPC 2.0) e `redforge-ui` (`egui`).

## Início rápido

```bash
cargo test --workspace
cargo run --release -p redforge-cli -- doctor
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel --persistent --security-profile strict --output-lang auto --dry-run
cargo run --release -p redforge-ui
```

Licenciado sob a **[Licença MIT](../../LICENSE)**. Contribuições em [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
