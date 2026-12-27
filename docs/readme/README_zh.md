<div align="center">

<img src="../assets/logo.png" alt="KOVAL logo: a hammer striking an anvil inside a blue hexagon" width="256" />

<img src="../assets/banner.png" alt="KOVAL. Faster code in any language. Same output, bit for bit. Less power, same work." width="960" />

# KOVAL

**面向系统工程师与 AI Agent 的多语言（`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`）进化式超优化引擎与差分竞技场。**

并行探索 `P1..Pn` 候选实现，强制执行 **SHA-256 逐位等价验证 + 两阶段内存安全检查**，<br />
统一对比延迟、Peak RSS、二进制体积与 AI Token 经济学效率。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · **简体中文** · [日本語](README_ja.md)</sub>

</div>

---

## 工作原理

<div align="center">
  <img src="../assets/architecture.png" alt="KOVAL v1.5.0 多语言优化流水线" width="960" />
</div>

- **不可变逐位验证器（Gate 1）与环境密钥隔离：** 基于二进制帧 ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）与对抗测试集锁定 SHA-256，所有候选进程强制 `env_clear()` + `bwrap --clearenv`，编译器调用自动剥离 API 密钥环境变量。
- **可插拔 `LanguageAdapter` 与两阶段安全验证：** 支持 **Rust**（`Forge`/`LLVM`、`-F unsafe-code`）、**Blood `v0.0.23`**（`caps: [.Stdio]` 编译器沙箱、`blood profile --alloc --heap-live` 与 `v1/ws` 缓存 GC）、**Zig `0.14.0`**（`ReleaseSafe → ReleaseFast`）、**C17 / C++20**（`ASan+UBSan → -O3`）和 **Rattle**（`strict` 强制 `rattle-proved`）。链式自举优化使 `review_ingest.rs` 提速 **7.93×**、`compiler.rs` 提速 **7.16×**（均在安全 Rust 中超越 C17 `-O3`）。
- **多语言差分竞技场与 CodeRabbit 评审学习（`redforge arena` / `ingest-reviews`）：** 对比延迟、加速比、Peak RSS、`blood profile` 与 `speedup / 1k tokens`，并自动将 PR/CodeRabbit 评审规则脱敏写入 SQLite。
- **MCP 服务器（8 个工具）与原生 GPU 界面：** `redforge mcp`（新增 `redforge_ingest_reviews`）与 `redforge-ui`（`egui`）。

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
