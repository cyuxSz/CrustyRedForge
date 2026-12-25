<div align="center">

<img src="../assets/logo.png" alt="CrustyRedForge ロゴ" width="180" />

# CrustyRedForge

**システムエンジニアと AI エージェントのための進化的 `Rust ⇄ Blood` スーパーオプティマイザ。**

`P1..Pn` 候補を並列探索し、**SHA-256 によるビット完全一致**を保証しながら、<br />
レイテンシ・Peak RSS・バイナリサイズを最小化します。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · **日本語**</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge バナー" width="960" />

</div>

---

## 仕組み

<div align="center">
  <img src="../assets/architecture.png" alt="CrustyRedForge v1.2.0 パイプライン図" width="960" />
</div>

- **不変ビット完全一致オラクル（Gate 1）：** バイナリフレーム ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）と敵対的コーパス（`--corpus-profile standard|security|stress`）で SHA-256 を固定。1 バイトでも異なれば **Delta-Debugging** と **自己修復ターン** を自動実行します。
- **`Rust ⇄ Blood` 往復探索 + デジタル論理：** **Blood `v0.0.22`** と **Rust**（**Forge** vs **LLVM**）を往復し、分岐レスデコーダ/MUX/SWAR、Gate 1.5（警告・DoS RSS 検出）、ターゲット別 **SQLite** メモリを活用します。
- **モード・ロールバック GC：** `--persistent`、`--security-profile strict|relaxed`、`--output-lang auto|rust|blood`、`--keep-gens 2`（元ソースを保持しつつ古いビルドを自動削除）、`redforge clean`。
- **MCP サーバー & ネイティブ GPU UI：** `redforge mcp`（`redforge_clean_workspace` 含む）および `redforge-ui`（`egui`）。

## クイックスタート

```bash
cargo test --workspace
cargo run --release -p redforge-cli -- doctor
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel --persistent --corpus-profile security --keep-gens 2 --security-profile strict --output-lang auto --dry-run
cargo run --release -p redforge-cli -- clean --workspace .redforge_tmp --keep-shared-cache
cargo run --release -p redforge-ui
```

**[MIT ライセンス](../../LICENSE)** の下で公開されています。コントリビュートは [`CONTRIBUTING.md`](../../CONTRIBUTING.md) をご覧ください。
