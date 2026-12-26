# CrustyRedForge Mandatory Kernel ABI Specification (v1.5.0)

Every optimizable kernel (Rust, Blood, Zig, C, C++, or Rattle) implements a minimal framed stream over `stdin`/`stdout`:

```text
Request stream  (stdin):  [u32_le len_0][bytes_0][u32_le len_1][bytes_1]... EOF
Response stream (stdout): [u32_le out_0][bytes_0][u32_le out_1][bytes_1]... EOF
```

## Optional GPU / Hardware Telemetry Side-Channel (`stderr`)
Kernels that invoke GPU compute (Vulkan / WGPU / Blood `ui`) MAY emit structured diagnostic lines on `stderr` without affecting `stdout` bit-exactness:

```text
REDFORGE_METRIC:gpu_ms=1.42
REDFORGE_METRIC:vram_kb=4096
```

The oracle parses these markers automatically while keeping `stdout` 100% pure for SHA-256 verification.

## Exit Codes & Timeouts
- `0`: Clean EOF after processing all frames.
- `!= 0`: Panic, trap, or malformed frame (Gate 1 fail).
- Exceeding `--timeout-ms` kills the child process immediately and records a `timeout` dead end in SQLite.
- Writing far more to `stdout` than the baseline did (over twice its output plus 1 MiB) or over 1 MiB to `stderr` kills the child process and fails Gate 1.
- The initial baseline stdout limit defaults to 256 MiB. Set `REDFORGE_BASELINE_MAX_STDOUT_BYTES` to a positive byte count to change it. Repeated benchmarks use twice the expected total output plus 1 MiB.
- A run may use up to 2 GiB of memory, in every language and in sanitizer builds too.
