<div align="center">

<img src="../assets/logo.png" alt="KOVAL logo: a hammer striking an anvil inside a blue hexagon" width="256" />

<img src="../assets/banner.png" alt="KOVAL. Faster code in any language. Same output, bit for bit. Less power, same work." width="960" />

# KOVAL

**Motor evolutivo multi-lenguaje (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) de superoptimización y Arena diferencial — para ingenieros de sistemas y agentes de IA.**

Explora candidatos `P1..Pn` en paralelo, exige **equivalencia bit-a-bit por SHA-256 + verificación de seguridad en 2 fases**,<br />
y mide latencia, Peak RSS, tamaño binario y economía de tokens de IA entre lenguajes de sistemas.

<sub>[English](../../README.md) · **Español** · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

</div>

---

## ¿Por qué KOVAL (y no solo IA)?

Un LLM solo genera buenas hipótesis, pero no puede medir hardware real ni atrapar divergencias silenciosas o fugas de memoria/credenciales. **KOVAL** cierra el ciclo con verificación determinista, aislamiento por capacidades y aprendizaje de revisiones:

- **Oráculo inmutable bit-a-bit (Puerta 1) + aislamiento `env_clear()`:** compila tu kernel base bajo el ABI binario ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) y fija un SHA-256 sobre frames deterministas, *fuzzing* y perfiles adversariales (`--corpus-profile standard|security|stress`). Cada candidato corre aislado con `env_clear()` + `bwrap --clearenv` / `prlimit` y cada compilador limpia llaves/tokens del entorno.
- **Adaptadores conectables + Blood `v0.0.23` con `caps: [.Stdio]`:** soporta **Rust** (`Forge` + `LLVM` con `-F unsafe-code`), **Blood `v0.0.23`** (`package.blood` bloqueado con `caps: [.Stdio]` + `test_caps: []`, `blood profile --alloc --heap-live` real y GC de cachés `v1/ws`), **Zig `0.14.0`** (`ReleaseSafe → ReleaseFast`), **C17 / C++20** (`ASan+UBSan → -O3`) y **Rattle** (`rattle-proved` en `strict`).
- **Arena multi-lenguaje (`redforge arena`):** enfrenta múltiples lenguajes contra el mismo oráculo SHA-256 generando tablas Markdown/JSON con Latencia, Speedup, Peak RSS, Binario, Garantía de Seguridad, perfilado de Blood y **Tokenomics** (`speedup / 1k tokens`).
- **Puerta 1.5 (12 categorías) + ingesta automática de CodeRabbit (`redforge ingest-reviews`):** penaliza warnings (`-2 pts`) y picos anti-DoS (`>2.5×`, `-25 pts`), ingiere comentarios reales de PRs/CodeRabbit en SQLite anonimizados automáticamente, y limpia builds + almacenes `v1/ws` huérfanos (`--keep-gens 2` y `redforge clean`).
- **Auto-optimizado (*dogfooding* encadenado 5×):** optimizó [`corpus.rs`](../../crates/redforge-core/src/corpus.rs) (**-26.2%**), [`contract.rs`](../../crates/redforge-core/src/contract.rs) en 2 pasadas (**3.80×** y **3.11×**), [`compiler.rs`](../../crates/redforge-core/src/compiler.rs) (**7.16×**) y [`review_ingest.rs`](../../crates/redforge-core/src/review_ingest.rs) en 3 generaciones encadenadas (**7.93×**, DFA Aho-Corasick `u16` en Rust seguro superando a C17 `-O3`).

---

## Cómo funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Diagrama del pipeline multi-lenguaje de KOVAL v1.5.0" width="960" />
</div>

## Arena Verificado — `kv_hash_kernel` (`strict` · `security` · SHA-256 `8947bd4462660cb5`)

| Lenguaje | Backend | Seguridad | Gate 1 | Mediana | Speedup | Peak RSS | Binario | Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` *(base)* | `forge-native` | `forbid(unsafe)` | `BIT-EXACT ✓` | `65.090 ms` | `1.03×` | `1,136 KB` | `349,792 B` | `+1.8` |
| `blood` | `blood-0.0.23` | `blood-caps[.Stdio]+check` | `BIT-EXACT ✓` | `23.649 ms` | **2.85×** | `8,336 KB` | `116,792 B` | `-52.7` |
| `zig` | `zig-0.14.0-safe->fast` | `zig-ReleaseSafe->Fast` | `BIT-EXACT ✓` | `21.289 ms` | **3.16×** | **`128 KB`** | `21,168 B` | **`+78.1`** |
| `c` | `clang-c17-asan->O3` | `C-ASan+UBSan->O3` | `BIT-EXACT ✓` | **`19.624 ms`** | **3.43×** | `512 KB` | **`14,576 B`** | **`+67.8`** |
| `cpp` | `clang++-c++20-asan->O3` | `C++-ASan+UBSan->O3` | `BIT-EXACT ✓` | `23.957 ms` | **2.81×** | `1,664 KB` | `14,688 B` | `+28.7` |

## Inicio Rápido

```bash
# Tests unitarios + E2E multi-lenguaje y seguridad (38/38)
cargo test --workspace

# Verificar toolchains (Rust, Forge, Blood v0.0.23, Zig, Clang/GCC, Rattle)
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

# Ingestar comentarios de CodeRabbit / PRs a memoria SQLite (anonimizados)
cargo run --release -p redforge-cli -- ingest-reviews --file pr_reviews.json --target my_kernel

# Limpiador interno (incluye Blood v1/ws), servidor MCP (8 herramientas) e interfaz GPU (egui)
cargo run --release -p redforge-cli -- clean --workdir .redforge_tmp --keep-shared-cache
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
cargo run --release -p redforge-ui
```

Consulta [`AGENTS.md`](../../AGENTS.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md) y la **[Licencia MIT](../../LICENSE)**.
