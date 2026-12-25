<div align="center">

<img src="../assets/logo.png" alt="CrustyRedForge ロゴ" width="180" />

# CrustyRedForge

**システムエンジニアと AI エージェントのための多言語（`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`）進化的スーパーオプティマイザ & 差分アリーナ。**

`P1..Pn` 候補を並列探索し、**SHA-256 ビット完全一致 + 2段階安全性検証**を保証しながら、<br />
レイテンシ・Peak RSS・バイナリサイズ・AI トークン効率を統一比較します。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · **日本語**</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge v1.4.0 バナー" width="960" />

</div>

---

## 仕組み

<div align="center">
  <img src="../assets/architecture.png" alt="CrustyRedForge v1.4.0 多言語最適化パイプライン図" width="960" />
</div>

- **不変ビット完全一致オラクル（Gate 1）：** バイナリフレーム ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）と敵対的コーパス（`--corpus-profile standard|security|stress`）で SHA-256 を固定。1 バイトの差異や sanitizer 検知で **Delta-Debugging** と **自己修復** を自動実行します。
- **プラグイン式 `LanguageAdapter` + 2段階安全検証：** **Rust**（`Forge`/`LLVM`、`-F unsafe-code`）、**Blood `v0.0.22`**、**Zig `0.14.0`**（`ReleaseSafe → ReleaseFast`）、**C17 / C++20**（`ASan+UBSan → -O3`）、**Rattle**（`strict` では `rattle-proved` 必須）に対応。内部 `compiler.rs` のドッグフーディングでは安全な Rust で **7.16×**（C17 `-O3` 超え）を達成しました。
- **多言語差分アリーナ & トークン効率（`redforge arena`）：** 同一 SHA-256 オラクルでレイテンシ・高速化倍率・Peak RSS・バイナリサイズ・安全保証・`speedup / 1k tokens` を比較出力します。
- **MCP サーバー（7 ツール）& ネイティブ GPU UI：** `redforge mcp`（`redforge_run_arena` 対応）および `redforge-ui`（`egui`）。

## クイックスタート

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

**[MIT ライセンス](../../LICENSE)** の下で公開されています。コントリビュートは [`CONTRIBUTING.md`](../../CONTRIBUTING.md) をご覧ください。
