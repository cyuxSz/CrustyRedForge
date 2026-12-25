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

- **Oráculo inmutable bit-a-bit (Puerta 1):** compila tu kernel base bajo el ABI binario ([`contracts/abi_spec.md`](../../contracts/abi_spec.md)) y fija un SHA-256 sobre frames deterministas, *fuzzing* y perfiles adversariales (`--corpus-profile standard|security|stress`: Unicode bidi/tags/C1, escapes ANSI, IDs dispersos y streams de 32 KiB). Cualquier divergencia dispara **delta-debugging** y turnos de **auto-reparación** preservando `(id, language, backend)`.
- **Ping-pong iterativo `Rust ⇄ Blood` (`P1..Pn`):** explora `N` variantes por generación con temperatura adaptativa por estancamiento (`0.25 → 0.72`) entre **Blood `v0.0.22`** y **Rust** (**Forge nativo** vs **LLVM**), guiado por patrones *branchless* de **decodificadores, MUX y compuertas SWAR**.
- **Puerta 1.5 + Telemetría aislada (Puerta 2):** penaliza warnings del compilador (`-2 pts` c/u, tope `-10`) y regresiones anti-DoS de Peak RSS (`>2.5×`, `-25 pts`), midiendo mediana/p95/stddev/jitter% sobre `TempInputFile` cacheados, `perf stat`, `blood profile` y tamaño binario.
- **GC deslizante cada 2 generaciones + SQLite por objetivo:** borra automáticamente compilaciones y binarios en `.shared_target` más viejos que `--keep-gens 2` (sin tocar nunca `baseline/`, campeones activos ni fuentes originales), incluye `redforge clean` + `redforge_clean_workspace`, y aísla `verified_rules`/`dead_ends` por objetivo.
- **Auto-optimizado (*dogfooding* 3×):** optimizó [`corpus.rs`](../../crates/redforge-core/src/corpus.rs) (**-26.2%**) y dos veces [`contract.rs`](../../crates/redforge-core/src/contract.rs): **3.8×** (`v1.1.0`) y otro **3.11× / -67.9%** (`v1.2.0`) con decodificador de 256 bits `[u64; 4]` + SWAR de 8 bytes seguro (`#![forbid(unsafe_code)]`) que superó a SSE2 `unsafe` (`30.86 ms` vs `32.61 ms`).

---

## Cómo funciona

<div align="center">
  <img src="../assets/architecture.png" alt="Diagrama del pipeline evolutivo de CrustyRedForge v1.2.0" width="960" />
</div>

1. **Baseline y Oráculo cacheado:** compila el kernel (`.rs` o `.blood`), genera el corpus (`standard|security|stress`), pre-codifica los wires en `TempInputFile` cacheados y fija el SHA-256 + métricas base.
2. **Beam Search `P1..Pn` adaptativo:** consulta `verified_rules` (priorizando el objetivo) y `dead_ends` aislados en SQLite, subiendo temperatura ante estancamiento.
3. **Puerta 1 + Auto-reparación + Puerta 1.5:** valida con el escáner léxico `[u64; 4]` + SWAR 8 B, compila en workspace aislado con `CARGO_TARGET_DIR` compartido, cuenta warnings y exige SHA-256 idéntico bajo *watchdog* `Condvar`.
4. **Puerta 2 + GC cada 2 generaciones:** mide supervivientes secuencialmente, aplica Gate 1.5 (warnings + anti-DoS RSS), limpia artefactos antiguos (`--keep-gens 2`), preserva `best_for_output_lang` y exporta el campeón incluso al detener con `Ctrl+C` o `STOP`.

---

## Modos, Perfiles de Seguridad, Corpus y GC

| Control | Flag / UI | Opciones | Comportamiento |
| :--- | :--- | :--- | :--- |
| **Modo Persistente** | `--persistent` | `false` *(default)* / `true` | Estándar para tras `patience = 2` (`min_delta = 1.5`). **Persistente** sube `patience = 8`, baja `min_delta = 0.25`, escala temperatura por estancamiento y corre hasta `max(generations, 25)` rondas hasta converger o `Ctrl+C` / `STOP`. |
| **Perfil de Seguridad** | `--security-profile` | `strict` *(default)* / `relaxed` | **`strict`** impone `#![forbid(unsafe_code)]`, `RUSTFLAGS="-F unsafe-code"`, escáner léxico Rust + Blood y *sandbox* Linux. **`relaxed`** permite `unsafe`/SIMD de extremo a extremo manteniendo Puerta 1 bit-exacta. |
| **Lenguaje de Salida** | `--output-lang` | `auto` *(default)* / `rust` / `blood` | Permite exploración intermedia `Rust ⇄ Blood`, preserva `best_for_output_lang` en todas las generaciones y entrega el campeón final en **`rust`**, **`blood`** o **`auto`**. |
| **Corpus Adversarial** | `--corpus-profile` | `standard` *(default)* / `security` / `stress` | Agrega sondas de seguridad (Unicode bidi/tags/C1, escapes ANSI, rutas) y estrés anti-DoS (IDs dispersos `10_000_000` / `u64::MAX`, streams de 32 KiB). |
| **GC de Compilaciones** | `--keep-gens` / `clean` | `2` *(default)* / `0..N` | Borra artefactos y binarios de `.shared_target` más viejos que `gen - keep_gens` sin tocar nunca `baseline/` ni archivos originales. `redforge clean` limpia bajo demanda. |

---

## Inicio Rápido

```bash
# Tests unitarios + E2E (27/27)
cargo test --workspace

# Verificar toolchains (Blood v0.0.22, Forge v0.2.3, Cargo)
cargo run --release -p redforge-cli -- doctor

# Modo persistente + corpus de estrés + GC cada 2 gens + salida en Rust
cargo run --release -p redforge-cli -- evolve \
  --target examples/kernels/blood_candidate/src/main.blood \
  --name mi_kernel \
  --persistent \
  --corpus-profile stress \
  --keep-gens 2 \
  --security-profile strict \
  --output-lang rust

# Limpiador interno de compilaciones (conserva fuentes originales y SQLite)
cargo run --release -p redforge-cli -- clean --workspace .redforge_tmp --keep-shared-cache

# Servidor MCP (JSON-RPC 2.0) para agentes IA
cargo run --release -p redforge-cli -- mcp --db redforge_memory.db

# Interfaz nativa GPU (egui)
cargo run --release -p redforge-ui
```

Consulta [`AGENTS.md`](../../AGENTS.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md) y la **[Licencia MIT](../../LICENSE)**.
