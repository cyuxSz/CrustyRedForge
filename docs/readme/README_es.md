<div align="center">

<img src="../assets/logo.png" alt="Logo de CrustyRedForge" width="180" />

# CrustyRedForge

**Motor evolutivo multi-lenguaje (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) de superoptimización y Arena diferencial — para ingenieros de sistemas y agentes de IA.**

Explora candidatos `P1..Pn` en paralelo, exige **equivalencia bit-a-bit por SHA-256 + verificación de seguridad en 2 fases**,<br />
y mide latencia, Peak RSS, tamaño binario y economía de tokens de IA entre lenguajes de sistemas.

<sub>[English](../../README.md) · **Español** · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge v1.4.0 Banner" width="960" />

</div>

---

## ¿Por qué CrustyRedForge (y no solo IA)?

Un LLM solo genera buenas hipótesis, pero no puede medir hardware real ni atrapar divergencias silenciosas o fugas de memoria. **CrustyRedForge** cierra el ciclo con verificación determinista y seguridad en 2 fases:

- **Oráculo inmutable bit-a-bit (Puerta 1):** compila tu kernel base bajo el ABI binario ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) y fija un SHA-256 sobre frames deterministas, *fuzzing* y perfiles adversariales (`--corpus-profile standard|security|stress`: Unicode bidi/tags/C1, escapes ANSI, IDs dispersos y streams de 32 KiB). Cualquier fallo dispara **delta-debugging** y **auto-reparación** preservando `(id, language, backend)`.
- **Adaptadores conectables (`LanguageAdapter`) y seguridad en 2 fases:** soporta **Rust** (`Forge` + `LLVM` con `-F unsafe-code`), **Blood `v0.0.22`** (`blood check` + `@budget`), **Zig `0.14.0`** (`-OReleaseSafe` en Puerta 1 → `-OReleaseFast` en Puerta 2), **C17 / C++20** (`ASan+UBSan` en Puerta 1 → `-O3` en Puerta 2) y **Rattle** (`rattle-proved` obligatorio en `strict`).
- **Arena multi-lenguaje (`redforge arena`):** enfrenta múltiples lenguajes contra el mismo oráculo SHA-256 generando tablas Markdown/JSON con Latencia, Speedup, Peak RSS, Binario, Garantía de Seguridad y **Tokenomics** (`prompt`, `completion`, `repair`, `speedup / 1k tokens`).
- **Puerta 1.5 + GC deslizante + SQLite por objetivo:** penaliza warnings (`-2 pts` en Rust/Blood/Zig/Clang/GCC) y picos anti-DoS de Peak RSS (`>2.5×`, `-25 pts`), borra compilaciones viejas (`--keep-gens 2`) sin tocar nunca tus archivos originales, e incluye `redforge clean` + `redforge_clean_workspace`.
- **Auto-optimizado (*dogfooding* 4×):** optimizó [`corpus.rs`](../../crates/redforge-core/src/corpus.rs) (**-26.2%**), dos veces [`contract.rs`](../../crates/redforge-core/src/contract.rs) (**3.8×** y **3.11×** superando SSE2 `unsafe`) y [`compiler.rs::count_compiler_warnings`](../../crates/redforge-core/src/compiler.rs) (**7.16×** en `v1.4.0`, superando incluso a C17 `-O3` con Rust `#![forbid(unsafe_code)]` gracias al feedback del Arena).

---

## Cómo funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Diagrama del pipeline multi-lenguaje de CrustyRedForge v1.4.0" width="960" />
</div>

## Arena Verificado — `kv_hash_kernel` (`strict` · `security` · SHA-256 `8947bd4462660cb5`)

| Lenguaje | Backend | Seguridad | Gate 1 | Mediana | Speedup | Peak RSS | Binario | Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` *(base)* | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `67.942 ms` | `0.96×` | `1,204 KB` | `349,792 B` | `-4.3` |
| `blood` | `blood-0.0.22` | `blood-check+@budget` | `BIT-EXACT ✓` | `24.018 ms` | **2.72×** | `8,328 KB` | `111,472 B` | `-53.4` |
| `zig` | `zig-0.14.0-safe->fast` | `zig-ReleaseSafe->Fast` | `BIT-EXACT ✓` | `21.592 ms` | **3.02×** | **`128 KB`** | `21,168 B` | **`+77.3`** |
| `c` | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | **`20.472 ms`** | **3.19×** | `512 KB` | **`14,576 B`** | **`+66.6`** |
| `cpp` | `clang++-c++20-asan->O3` | `C++-ASan+UBSan->O3` | `BIT-EXACT ✓` | `21.372 ms` | **3.05×** | `1,664 KB` | `14,688 B` | `+30.3` |

## Inicio Rápido

```bash
# Tests unitarios + E2E multi-lenguaje (32/32)
cargo test --workspace

# Verificar toolchains (Rust, Forge, Blood, Zig, Clang/GCC, Rattle)
cargo run --release -p redforge-cli -- doctor

# Correr el Arena multi-lenguaje de 6 entradas (bit-exacto)
cargo run --release -p redforge-cli -- arena \
  --target examples/kernels/rust_baseline/src/main.rs \
  --entry rust:forge:examples/kernels/rust_baseline/src/main.rs \
  --entry blood:blood:examples/kernels/blood_candidate/src/main.blood \
  --entry zig:zig-fast:examples/kernels/zig_candidate/src/main.zig \
  --entry c:clang:examples/kernels/c_candidate/src/main.c \
  --entry cpp:clang:examples/kernels/cpp_candidate/src/main.cpp \
  --security-profile strict --corpus-profile security

# Evolución multi-lenguaje convergiendo a Rust strict
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/rust_baseline/src/main.rs \
  --explore rust,blood,zig,c --output-lang rust --security-profile strict \
  --corpus-profile security --keep-gens 2 --dry-run

# Limpiador interno, servidor MCP (7 herramientas) e interfaz GPU (egui)
cargo run --release -p redforge-cli -- clean --workdir .redforge_tmp --keep-shared-cache
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
cargo run --release -p redforge-ui
```

Consulta [`AGENTS.md`](../../AGENTS.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md) y la **[Licencia MIT](../../LICENSE)**.
