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
  <img src="../assets/architecture.png" alt="CrustyRedForge v1.1.0 パイプライン図" width="960" />
</div>

- **不変ビット完全一致オラクル（Gate 1）：** バイナリフレーム ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）で 492 フレームの SHA-256 を固定。1 バイトでも異なれば **Delta-Debugging による最小反例縮小** と **自己修復ターン** を自動実行します。
- **`Rust ⇄ Blood` 往復探索（`P1..Pn`）：** **Blood `v0.0.22`** と **Rust**（**Forge ネイティブ** vs **LLVM**）を往復し、学習した `verified_rules` と `dead_ends` を **SQLite** に永続化します。
- **モードとフラグ：** `--persistent`（収束または `Ctrl+C` まで継続最適化）、`--security-profile strict|relaxed`（既定 `strict` は `#![forbid(unsafe_code)]` を強制、`relaxed` は Gate 1 ビット完全一致を維持しつつ `unsafe`/SIMD を許可）、`--output-lang auto|rust|blood`。
- **MCP サーバー & ネイティブ GPU UI：** `redforge mcp`（JSON-RPC 2.0）および `redforge-ui`（`egui`）。

## クイックスタート

```bash
cargo test --workspace
cargo run --release -p redforge-cli -- doctor
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --name kv_hash_kernel --persistent --security-profile strict --output-lang auto --dry-run
cargo run --release -p redforge-ui
```

**[MIT ライセンス](../../LICENSE)** の下で公開されています。コントリビュートは [`CONTRIBUTING.md`](../../CONTRIBUTING.md) をご覧ください。
