<div align="center">

<img src="../assets/logo.png" alt="CrustyRedForge 徽标" width="180" />

# CrustyRedForge

**面向系统工程师与 AI Agent 的 `Rust ⇄ Blood` 进化式超优化引擎。**

并行探索 `P1..Pn` 候选实现，强制执行 **SHA-256 逐位等价验证**，<br />
在可配置的安全策略与目标输出语言下最小化延迟、Peak RSS 与二进制体积。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · **简体中文** · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge 横幅" width="960" />

</div>

---

## 工作原理

<div align="center">
  <img src="../assets/architecture.png" alt="CrustyRedForge v1.0.4 进化式优化流水线" width="960" />
</div>

- **不可变逐位验证器（Gate 1）：** 基于二进制帧 ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）对 492 个边界、属性测试与模糊测试帧锁定 SHA-256。任何单字节偏差都会自动触发 **Delta-Debugging 最小反例缩减** 与定向 **自愈修复**。
- **`Rust ⇄ Blood` 双向迭代（`P1..Pn`）：** 在 **Blood `v0.0.22`**（零生命周期负担、`@overflow(wrap)`、`@budget`）与 **Rust**（**Forge 原生后端** vs **LLVM**）之间并行演化，并通过 **SQLite** 持久化 `verified_rules` 与 `dead_ends`。
- **模式与标志：** `--persistent`（持续优化直至收敛或 `Ctrl+C`）、`--security-profile strict|relaxed`（默认 `strict` 强制 `#![forbid(unsafe_code)]`；`relaxed` 允许 `unsafe`/SIMD 极限优化且保持 Gate 1 逐位等价）、`--output-lang auto|rust|blood`。
- **MCP 服务器与原生 GPU 界面：** `redforge mcp`（JSON-RPC 2.0）与 `redforge-ui`（`egui`）。

## 快速开始

```bash
cargo test --workspace
cargo run --release -p redforge-cli -- doctor
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel --persistent --security-profile strict --output-lang auto --dry-run
cargo run --release -p redforge-ui
```

基于 **[MIT 许可证](../../LICENSE)** 开源。欢迎查看 [`CONTRIBUTING.md`](../../CONTRIBUTING.md) 参与贡献。
