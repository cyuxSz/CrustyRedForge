<div align="center">

<img src="../assets/logo.png" alt="Logo de CrustyRedForge" width="180" />

# CrustyRedForge

**Motor evolutivo multi-lenguaje (`Rust ⇄ Blood ⇄ Zig ⇄ C/C++ ⇄ Rattle`) de superoptimización y Arena diferencial — para ingenieros de sistemas y agentes de IA.**

Explora candidatos `P1..Pn` en paralelo, exige **equivalencia bit-a-bit por SHA-256 + verificación de seguridad en 2 fases**,<br />
y mide latencia, Peak RSS, tamaño binario y economía de tokens de IA entre lenguajes de sistemas.

<sub>[English](../../README.md) · **Español** · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge v1.5.0 Banner" width="960" />

</div>

---

## ¿Por qué CrustyRedForge (y no solo IA)?

Un LLM solo genera buenas hipótesis, pero no puede medir hardware real ni atrapar divergencias silenciosas o fugas de memoria/credenciales. **CrustyRedForge** cierra el ciclo con verificación determinista, aislamiento por capacidades y aprendizaje de revisiones:

- **Oráculo inmutable bit-a-bit (Puerta 1) + aislamiento `env_clear()`:** compila tu kernel base bajo el ABI binario ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) y fija un SHA-256 sobre frames deterministas, *fuzzing* y perfiles adversariales (`--corpus-profile standard|security|stress`). Los candidatos arrancan con el entorno limpio y los compiladores retiran las variables sensibles.
- **Adaptadores conectables + Blood `v0.0.24` con `caps: [.Stdio]`:** soporta **Rust** (`Forge` + `LLVM` con `-F unsafe-code`), **Blood `v0.0.24`** (`package.blood` bloqueado con `caps: [.Stdio]` + `test_caps: []`, `blood profile --alloc --heap-live` real y GC de cachés `v1/ws`), **Zig `0.14.0`** (`ReleaseSafe → ReleaseFast`), **C17 / C++20** (`ASan+UBSan → -O3`) **Go** (solo biblioteca estándar) y **Rattle** (`rattle-proved` en `strict`). Un módulo experimental compara funciones de **JavaScript** (`redforge js`).
- **Arena multi-lenguaje (`redforge arena`):** enfrenta múltiples lenguajes contra el mismo oráculo SHA-256 generando tablas Markdown/JSON con Latencia, Speedup, Peak RSS, Binario, Garantía de Seguridad, perfilado de Blood y **Tokenomics** (`speedup / 1k tokens`).
- **Puerta 1.5 (12 categorías) + ingesta automática de CodeRabbit (`redforge ingest-reviews`):** penaliza warnings (`-2 pts`) y picos anti-DoS (`>2.5×`, `-25 pts`), ingiere comentarios reales de PRs/CodeRabbit en SQLite anonimizados automáticamente, y limpia builds + almacenes `v1/ws` huérfanos (`--keep-gens 2` y `redforge clean`).
- **Auto-optimizado (*dogfooding* encadenado 5×):** optimizó [`corpus.rs`](../../crates/redforge-core/src/corpus.rs) (**-26.2%**), [`contract.rs`](../../crates/redforge-core/src/contract.rs) en 2 pasadas (**3.80×** y **3.11×**), [`compiler.rs`](../../crates/redforge-core/src/compiler.rs) (**7.16×**) y [`review_ingest.rs`](../../crates/redforge-evolve/src/review_ingest.rs) en 3 generaciones encadenadas (**7.93×**, DFA Aho-Corasick `u16` en Rust seguro superando a C17 `-O3`).

---

## Cómo funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Diagrama del pipeline multi-lenguaje de CrustyRedForge v1.5.0" width="960" />
</div>

## Aislamiento y límites

Los filtros detectan patrones conocidos. **La barrera durante la ejecución es bubblewrap** en Linux. En Debian o Ubuntu, instala el paquete con `sudo apt install bubblewrap` y comprueba que `redforge doctor` indique `bwrap` o `bwrap+prlimit`. Los compiladores se ejecutan en el equipo anfitrión. Usa una máquina dedicada o virtual si el código no es de confianza.

En modo estricto se exige bubblewrap para propuestas del modelo, lotes JSON y `candidate_code` de MCP. Solo para código de confianza, puedes usar `--allow-unsandboxed` en `arena` o `evolve`, o `allow_unsandboxed: true` en MCP. Sin encierro, el programa puede acceder a tus archivos y a la red. Los archivos indicados con `--entry` o `--candidate` y los ejemplos de `--dry-run` siguen funcionando con un aviso. Si se pide `--dry-run` junto con un lote, se usan los ejemplos internos. Las reparaciones del modelo requieren encierro o autorización. Cada medición de MCP devuelve `sandbox` y `sandbox_warning`.

C y C++ admiten una lista de cabeceras estándar entre ángulos y permiten `fread` y `fwrite`. En Zig usa `std.io` para los flujos estándar. En Rust se rechazan macros que formen rutas, invocaciones o atributos con variables. Estos filtros también detectan consultas a la configuración de compilación.

Cada compilación o mezcla de perfiles dispone de 120 segundos y 1 MiB por flujo de salida. En Linux, si está disponible, `prlimit` limita los datos y cada archivo a 4 GiB. En Unix se detiene el grupo de procesos. La reparación recibe la clase de fallo, el código de salida o la primera diferencia y las longitudes. Los errores del compilador se depuran y recortan a 4 KiB. El texto del candidato se marca como no fiable en el informe local.

Usa una carpeta de trabajo dedicada. Tanto `clean` como MCP comprueban la marca `.redforge-workspace` antes de borrar compilaciones, incluidas las de `g25_*`. Se exceptúan `.redforge_tmp` y `.redforge_*_tmp`.

## Arena verificada — `kv_hash_kernel` (`strict` · `security` · 496 cuadros × 6)

Medido con `redforge arena` el 27 de diciembre de 2026 en un contenedor de Kaggle (Linux x86\_64), a partir de [`arena.json`](arena.json). Ese contenedor no permite `bwrap`, así que solo se aplicó `prlimit`. Cada mejora es un duelo por turnos con entradas que la búsqueda no vio, con su intervalo del 95 %:

<!-- arena table: generated, see readme_figures.rs -->
| ID | Lenguaje | Compilador | Mediana | Mejora [95 %] | Sin arranque | Pico de RAM | Binario |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| — | `rust` | *el original* | `32.385 ms` | — | — | `2,436 KB` | `349,736 B` |
| `P1` | `rust` | `forge-native` | `33.035 ms` | `0.99x [0.94, 1.02]` empate | — | `2,372 KB` | `349,736 B` |
| `P2` | `rust` | `forge-llvm` | `36.332 ms` | `0.92x [0.90, 0.94]` | `0.92x` | `2,336 KB` | `331,696 B` |
| `P3` | `blood` | `blood-0.0.24` | `11.283 ms` | `2.99x [2.91, 3.09]` | `3.67x` | `1,948 KB` | `117,744 B` |
| `P4` | `zig` | `zig-0.14.0-safe->fast` | `11.299 ms` | **`2.77x [2.73, 2.88]` gana** | `3.09x` | `360 KB` | `21,168 B` |
| `P5` | `c` | `clang-c17-asan->O3` | `10.280 ms` | `2.97x [2.87, 3.03]` | `3.67x` | `1,400 KB` | `14,576 B` |
| `P6` | `cpp` | `clang++-c++20-asan->O3` | `11.847 ms` | `2.45x [2.38, 2.51]` | `3.44x` | `3,748 KB` | `14,688 B` |
| `P7` | `go` | `go-1.27.5` | `12.676 ms` | `2.39x [2.23, 2.46]` | `3.42x` | `1,940 KB` | `1,335,456 B` |

`strict` · `security` · `496` × 6 · SHA-256 `8947bd4462660cb5…` · `prlimit`
<!-- end of arena table -->

Decide el tiempo del proceso completo. Gana la mejor puntuación, que también cuenta memoria y tamaño, así que no siempre es el más rápido. El resultado depende de la máquina: el 26 de diciembre, en una de GitHub y dentro de `bwrap`, Zig, C y Blood iban cerca del doble de rápido que el original.

## Inicio Rápido

```bash
# Tests unitarios + E2E multi-lenguaje y seguridad
cargo test --workspace

# Ver qué lenguajes están listos e instalar los que falten tras un sí
cargo run --release -p redforge-cli -- modules
cargo run --release -p redforge-cli -- setup blood zig go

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

# Limpiador interno (incluye Blood v1/ws), servidor MCP (12 herramientas) e interfaz GPU (egui)
cargo run --release -p redforge-cli -- clean --workdir .redforge_tmp --keep-shared-cache
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db
cargo run --release -p redforge-ui
```

Consulta [`AGENTS.md`](../../AGENTS.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md) y la **[Licencia MIT](../../LICENSE)**.
