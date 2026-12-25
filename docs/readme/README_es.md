<div align="center">

<img src="../assets/logo.png" alt="Logo de CrustyRedForge" width="180" />

# CrustyRedForge

**Motor evolutivo de superoptimización `Rust ⇄ Blood` — creado para ingenieros de sistemas y agentes de IA.**

Explora candidatos `P1..Pn` en paralelo, exige **equivalencia bit-a-bit por SHA-256**,<br />
y minimiza latencia, Peak RSS y tamaño binario con perfiles de seguridad y lenguaje de salida configurables.

<sub>[English](../../README.md) · **Español** · [Português (Brasil)](README_pt-BR.md) · [简体中文](README_zh.md) · [日本語](README_ja.md)</sub>

<br />

<img src="../assets/banner.png" alt="CrustyRedForge Banner" width="960" />

</div>

---

## ¿Por qué CrustyRedForge (y no solo IA)?

Un LLM solo genera buenas hipótesis, pero no puede medir hardware real ni atrapar divergencias silenciosas de un bit. **CrustyRedForge** cierra el ciclo con verificación determinista:

- **Oráculo inmutable bit-a-bit (Puerta 1):** compila tu kernel base bajo el ABI binario ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) y fija un SHA-256 sobre 492 frames de borde, *property-based* y *fuzzing*. Cualquier divergencia dispara **delta-debugging** (encoge el contraejemplo a los bytes mínimos) y turnos de **auto-reparación** preservando `(id, language, backend)`.
- **Ping-pong iterativo `Rust ⇄ Blood` (`P1..Pn`):** explora `N` variantes por generación entre **Blood `v0.0.22`** (sin fricción de *lifetimes*, `@overflow(wrap)`, `@budget`, `blood check` ~0.2 s) y **Rust** (**Forge nativo** ~40–60 ms vs **LLVM** para máximo SIMD/LTO).
- **Telemetría aislada de hardware (Puerta 2):** mide mediana/p95/stddev, Peak RSS, *page faults*, `perf stat` (`IPC`, `cache_misses`, `branch_misses`), `blood profile` y tamaño binario.
- **Memoria evolutiva en SQLite:** persiste `verified_rules` y `dead_ends` entre corridas para no repetir callejones sin salida.
- **Auto-optimizado (*dogfooding*):** CrustyRedForge optimizó tanto su [`corpus.rs`](../../crates/redforge-core/src/corpus.rs) (**-26.2% latencia**) como su escáner de seguridad y extractor JSON en [`contract.rs`](../../crates/redforge-core/src/contract.rs) (**3.8× / -73.8% latencia**, despacho de un pase `[u16; 256]` léxico sin falsos positivos en literales/comentarios).

---

## Cómo funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Diagrama del pipeline evolutivo de CrustyRedForge v1.1.0" width="960" />
</div>

1. **Baseline y Oráculo:** compila el kernel (`.rs` o `.blood`), genera 492 frames deterministas y fija el SHA-256 + métricas base.
2. **Beam Search `P1..Pn`:** cada generación propone `N` reescrituras entre Blood `v0.0.22`, Rust/Forge y Rust/LLVM usando `verified_rules` y `dead_ends` deduplicados en SQLite.
3. **Puerta 1 + Auto-reparación:** valida con el escáner léxico *zero-alloc* (Rust + Blood I/O/FFI), compila en workspace aislado con `CARGO_TARGET_DIR` compartido y exige SHA-256 idéntico bajo *watchdog* `Condvar`. Los fallos se reparan con `stderr` o `shrunk_hex`.
4. **Puerta 2 + Selección:** mide supervivientes secuencialmente sobre un `TempInputFile` compartido, preserva `best_for_output_lang` ante truncamientos del beam y exporta el campeón incluso al detener con `Ctrl+C` o `STOP`.

---

## Modos, Perfiles de Seguridad y Lenguaje de Salida

| Control | Flag / UI | Opciones | Comportamiento |
| :--- | :--- | :--- | :--- |
| **Modo Persistente** | `--persistent` | `false` *(default)* / `true` | Estándar para tras `patience = 2` (`min_delta = 1.5`). **Persistente** sube `patience = 8`, baja `min_delta = 0.25` y corre hasta `max(generations, 25)` rondas hasta converger o `Ctrl+C` cooperativo / botón `STOP` (exportando el mejor campeón parcial). |
| **Perfil de Seguridad** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** impone `#![forbid(unsafe_code)]`, `RUSTFLAGS="-F unsafe-code"`, escáner léxico Rust + Blood y *sandbox* Linux. **`relaxed`** permite `unsafe`/SIMD de extremo a extremo manteniendo Puerta 1 bit-exacta. |
| **Lenguaje de Salida** | `--output-lang` | `auto` *(default)* / `rust` / `blood` | Permite exploración intermedia `Rust ⇄ Blood`, preserva `best_for_output_lang` a lo largo de todas las generaciones y entrega el campeón final en **`rust`**, **`blood`** o **`auto`**. |

---

## Inicio Rápido

```bash
# Tests unitarios + E2E (21/21)
cargo test --workspace

# Verificar toolchains (Blood v0.0.22, Forge v0.2.3, Cargo)
cargo run --release -p redforge-cli -- doctor

# Modo persistente + seguridad estricta + salida forzada en Rust (o Blood)
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/blood_candidate/src/main.blood \
  --name mi_kernel \
  --persistent \
  --security-profile strict \
  --output-lang rust

# Servidor MCP (JSON-RPC 2.0) para agentes IA
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db

# Interfaz nativa GPU (egui)
cargo run --release -p redforge-ui
```

Consulta [`AGENTS.md`](../../AGENTS.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md) y la **[Licencia MIT](../../LICENSE)**.
