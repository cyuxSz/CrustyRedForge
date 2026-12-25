<div align="center">

<img src="../assets/logo.png" alt="CrustyRedForge 徽标" width="180" />

# CrustyRedForge

**面向系统工程师与 AI Agent 的多语言（`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`）进化式超优化引擎与差分竞技场。**

并行探索 `P1..Pn` 候选实现，强制执行 **SHA-256 逐位等价验证 + 两阶段内存安全检查**，<br />
统一对比延迟、Peak RSS、二进制体积与 AI Token 经济学效率。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · **简体中文** · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge v1.4.0 横幅" width="960" />

</div>

---

## 工作原理

<div align="center">
  <img src="../assets/architecture.png" alt="CrustyRedForge v1.4.0 多语言优化流水线" width="960" />
</div>

- **不可变逐位验证器（Gate 1）：** 基于二进制帧 ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）与对抗测试集（`--corpus-profile standard|security|stress`）锁定 SHA-256；任何单字节偏差或 sanitizer 报错都会触发 **Delta-Debugging** 与 **自愈修复**。
- **可插拔 `LanguageAdapter` 与两阶段安全验证：** 支持 **Rust**（`Forge`/`LLVM`、`-F unsafe-code`）、**Blood `v0.0.22`**、**Zig `0.14.0`**（`ReleaseSafe → ReleaseFast`）、**C17 / C++20**（`ASan+UBSan → -O3`）和 **Rattle**（`strict` 强制 `rattle-proved`）。在内部 `compiler.rs` 狗食实验中，跨语言对比启发了 32B SWAR 锚点扫描，使安全 Rust 提速 **7.16×**（超越 C17 `-O3`）。
- **多语言差分竞技场与 Token 经济学（`redforge arena`）：** 在同一 SHA-256 基准下输出延迟、加速比、Peak RSS、二进制体积、安全保障与 `speedup / 1k tokens`。
- **MCP 服务器（7 个工具）与原生 GPU 界面：** `redforge mcp`（新增 `redforge_run_arena`）与 `redforge-ui`（`egui`）。

## 快速开始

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

基于 **[MIT 许可证](../../LICENSE)** 开源。欢迎查看 [`CONTRIBUTING.md`](../../CONTRIBUTING.md) 参与贡献。
