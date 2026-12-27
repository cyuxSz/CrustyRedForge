<div align="center">

<img src="../assets/logo.png" alt="KOVAL logo: a hammer striking an anvil inside a blue hexagon" width="256" />

<img src="../assets/banner.png" alt="KOVAL. Faster code in any language. Same output, bit for bit. Less power, same work." width="960" />

# KOVAL

**システムエンジニアと AI エージェントのための多言語（`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`）進化的スーパーオプティマイザ & 差分アリーナ。**

`P1..Pn` 候補を並列探索し、**SHA-256 ビット完全一致 + 2段階安全性検証**を保証しながら、<br />
レイテンシ・Peak RSS・バイナリサイズ・AI トークン効率を統一比較します。

<sub>[English](../../README.md) · [Español](README_es.md) · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · **日本語**</sub>

</div>

---

## 仕組み

<div align="center">
  <img src="../assets/architecture.png" alt="KOVAL v1.5.0 多言語最適化パイプライン図" width="960" />
</div>

- **不変ビット完全一致オラクル（Gate 1）+ 環境変数・シークレット隔離：** バイナリフレーム ABI（[`contracts/abi_spec.md`](../../contracts/abi_spec.md)）で SHA-256 を固定し、すべての候補実行に `env_clear()` + `bwrap --clearenv`、コンパイラ実行に秘密変数除去を適用します。
- **プラグイン式 `LanguageAdapter` + 2段階安全検証：** **Rust**（`Forge`/`LLVM`、`-F unsafe-code`）、**Blood `v0.0.23`**（`caps: [.Stdio]` コンパイラ隔離、`blood profile --alloc --heap-live`、`v1/ws` キャッシュ GC）、**Zig `0.14.0`**（`ReleaseSafe → ReleaseFast`）、**C17 / C++20**（`ASan+UBSan → -O3`）、**Rattle**（`rattle-proved` 必須）に対応。連鎖ドッグフーディングにより安全な Rust で `review_ingest.rs` **7.93×**、`compiler.rs` **7.16×**（いずれも C17 `-O3` 超え）を達成しました。
- **多言語差分アリーナ & CodeRabbit レビュー学習（`redforge arena` / `ingest-reviews`）：** 同一 SHA-256 オラクルで性能と `speedup / 1k tokens` を比較し、PR/CodeRabbit レビューを匿名化して SQLite に蓄積します。
- **MCP サーバー（8 ツール）& ネイティブ GPU UI：** `redforge mcp`（`redforge_ingest_reviews` 対応）および `redforge-ui`（`egui`）。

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
