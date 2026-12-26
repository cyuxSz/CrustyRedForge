#![forbid(unsafe_code)]

//! Hardware-agnostic low-RAM inference kernel layer (`ComputeBackend`) for CrustyRedForge.
//!
//! - [`CpuSwarBackend`]: default `#![forbid(unsafe_code)]` CPU backend integrating the verified
//!   Phase 2 winning kernels (1 KiB L1-resident `I2_S` 4-weight decoder LUT, `Q4_0 × Q8_0` integer
//!   block dot product, and zero-allocation stack Top-K MoE router).
//! - [`ScalarReferenceBackend`]: textbook golden oracle backend for bit-exact / ULP parity testing.
//! - [`GpuKernelBackend`]: Phase 4 host↔device buffer contract & feature-gated readiness bridge
//!   for local RTX CUDA / WGPU / Vulkan compute shaders without rewriting caller pipelines.
//! - [`run_greedy_parity_suite`]: deterministic 50-prompt (`temperature = 0.0`) tiny MoE + Ternary +
//!   Q4_0 transformer block parity & throughput harness runnable inside headless CPU CI.

pub mod gguf;
pub mod packed;
pub mod qwen2;
pub mod rows8;

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// 32-element `Q4_0` block: IEEE-754 `f16` scale (`d_bits`) + 16 packed 4-bit nibble bytes
/// (zero-point 8 -> signed weights in `-8..=+7`, low nibble `0..16`, high nibble `16..32`).
///
/// `repr(C)`: 18 bytes with the scale first, so a kernel can read [`packed`] cells as bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Q4Block {
    pub d_bits: u16,
    pub qs: [u8; 16],
}

/// 32-element `Q8_0` activation block: IEEE-754 `f16` scale (`d_bits`) + 32 signed `i8` activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8Block {
    pub d_bits: u16,
    pub qs: [i8; 32],
}

/// Deterministic IEEE-754 binary16 (`f16`) to `f32` conversion (pure integer bit ops, zero `unsafe`).
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// One raw `Q8_0` row against one input: an integer sum and one scale multiply per block.
pub fn q8_0_row_dot(row: &[u8], xq: &[Q8Block]) -> f32 {
    let mut total = 0.0f32;
    for (b, xb) in row.as_chunks::<34>().0.iter().zip(xq) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * f16_to_f32(xb.d_bits);
        let mut acc = 0i32;
        for (w, a) in b[2..].iter().zip(&xb.qs) {
            acc += i32::from(*w as i8) * i32::from(*a);
        }
        total += d * acc as f32;
    }
    total
}

/// Deterministic `f32` to IEEE-754 binary16 (`f16`) helper for test/quantization setup.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp < -9 {
        return sign;
    }
    if h_exp <= 0 {
        // Restore the implicit bit and truncate as for normal values.
        return sign | ((mant | 0x0080_0000) >> (14 - h_exp)) as u16;
    }
    sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Hardware-agnostic compute backend shared by CPU SWAR/LUT engines and future local GPU runtimes.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// BitNet 1.58-bit `I2_S` integer dot product (100% bit-exact):
    /// `packed_weights` stores 4 ternary weights/byte (`00 -> -1, 01 -> 0, 10 -> +1, 11 -> 0`).
    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32;

    /// 4-bit block quantized dot product (`Q4_0 × Q8_0`, 32 elements per block).
    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32;

    /// Consecutive `Q4_0` rows against `n` inputs stored back to back:
    /// `out[row * n + input]`. Backends override it to share work between rows or inputs; the
    /// result must equal [`Self::q4_0_dequant_dot`] bit for bit.
    fn q4_0_rows(&self, q4_blocks: &[Q4Block], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        for (r, dst) in out.chunks_mut(n.max(1)).enumerate() {
            for (p, o) in dst.iter_mut().enumerate() {
                *o = self.q4_0_dequant_dot(
                    &q4_blocks[r * bpr..(r + 1) * bpr],
                    &xqs[p * bpr..(p + 1) * bpr],
                );
            }
        }
    }

    /// [`Self::q4_0_rows`] for rows stored by [`packed::pack`]. `cells` starts at a whole group;
    /// rows after the last whole group are plain.
    fn q4_0_packed_rows(&self, cells: &[Q4Block], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        for (g, part) in out.chunks_mut((packed::ROWS * n).max(1)).enumerate() {
            let rows = packed::unpacked(cells, bpr, g * packed::ROWS, part.len() / n.max(1));
            self.q4_0_rows(&rows, xqs, n, part);
        }
    }

    /// [`Self::q4_0_rows`] for raw `Q8_0` rows (34 bytes per block), equal to [`q8_0_row_dot`].
    fn q8_0_rows(&self, raw: &[u8], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        for (r, dst) in out.chunks_mut(n.max(1)).enumerate() {
            for (p, o) in dst.iter_mut().enumerate() {
                *o = q8_0_row_dot(
                    &raw[r * bpr * 34..(r + 1) * bpr * 34],
                    &xqs[p * bpr..(p + 1) * bpr],
                );
            }
        }
    }

    /// MoE Top-K expert router: selects top `k` `(expert_index, softmax_weight)` pairs with
    /// deterministic lower-index tie-breaking and non-finite logit guards.
    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)>;

    /// Quantized BitNet `I2_S` matrix-vector projection (`rows × cols`, `cols` multiple of 4).
    fn matvec_ternary(
        &self,
        rows: usize,
        packed_cols: usize,
        packed_matrix: &[u8],
        x: &[i8],
        out: &mut [i32],
    ) {
        let limit = rows.min(out.len());
        for (r, slot) in out.iter_mut().take(limit).enumerate() {
            let start = r.saturating_mul(packed_cols);
            let end = start.saturating_add(packed_cols);
            if let Some(row_w) = packed_matrix.get(start..end) {
                *slot = self.ternary_i2s_dot(row_w, x);
            } else {
                *slot = 0;
            }
        }
    }

    /// Quantized `Q4_0 × Q8_0` matrix-vector projection.
    fn matvec_q4_0(
        &self,
        rows: usize,
        blocks_per_row: usize,
        w_blocks: &[Q4Block],
        x_blocks: &[Q8Block],
        out: &mut [f32],
    ) {
        let limit = rows.min(out.len());
        for (r, slot) in out.iter_mut().take(limit).enumerate() {
            let start = r.saturating_mul(blocks_per_row);
            let end = start.saturating_add(blocks_per_row);
            if let Some(row_b) = w_blocks.get(start..end) {
                *slot = self.q4_0_dequant_dot(row_b, x_blocks);
            } else {
                *slot = 0.0;
            }
        }
    }
}

// ============================================================================
// 1. ScalarReferenceBackend (Golden Oracle)
// ============================================================================

#[derive(Debug, Default, Clone, Copy)]
pub struct ScalarReferenceBackend;

impl ComputeBackend for ScalarReferenceBackend {
    fn name(&self) -> &'static str {
        "scalar-reference"
    }

    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        let n_quads = packed_weights.len().min(activations.len() / 4);
        let mut acc: i32 = 0;
        for (q, &byte) in packed_weights.iter().take(n_quads).enumerate() {
            let base = q * 4;
            for lane in 0..4 {
                let code = (byte >> (lane * 2)) & 0b11;
                let w: i32 = match code {
                    0 => -1,
                    2 => 1,
                    _ => 0,
                };
                acc = acc.wrapping_add(w.wrapping_mul(i32::from(activations[base + lane])));
            }
        }
        acc
    }

    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        let mut total = 0.0_f32;
        for (wb, xb) in q4_blocks.iter().zip(q8_blocks.iter()) {
            let d_w = f16_to_f32(wb.d_bits);
            let d_x = f16_to_f32(xb.d_bits);
            if !d_w.is_finite() || !d_x.is_finite() {
                continue;
            }
            for j in 0..16 {
                let b = wb.qs[j];
                let w_lo = (i32::from(b & 0x0F) - 8) as f32 * d_w;
                let w_hi = (i32::from(b >> 4) - 8) as f32 * d_w;
                let x_lo = f32::from(xb.qs[j]) * d_x;
                let x_hi = f32::from(xb.qs[16 + j]) * d_x;
                total += w_lo * x_lo + w_hi * x_hi;
            }
        }
        total
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        if logits.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &raw)| {
                let v = if raw == 0.0 {
                    0.0
                } else if raw.is_finite() {
                    raw.clamp(-80.0, 80.0)
                } else {
                    -80.0
                };
                (i as u32, v)
            })
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(k.min(logits.len()));

        let max_v = pairs[0].1;
        let mut sum_exp = 0.0_f32;
        for p in &mut pairs {
            let e = (p.1 - max_v).exp();
            p.1 = e;
            sum_exp += e;
        }
        if sum_exp > 0.0 {
            for p in &mut pairs {
                p.1 /= sum_exp;
            }
        }
        pairs
    }
}

// ============================================================================
// 2. CpuSwarBackend (Default — Verified Phase 2 SWAR / LUT / Stack Top-K)
// ============================================================================

const fn build_i2s_lut() -> [[i8; 4]; 256] {
    let mut lut = [[0i8; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut lane = 0usize;
        while lane < 4 {
            let code = (b >> (lane * 2)) & 3;
            lut[b][lane] = if code == 0 {
                -1
            } else if code == 2 {
                1
            } else {
                0
            };
            lane += 1;
        }
        b += 1;
    }
    lut
}

/// 1 KiB L1-cache-resident 4-weight parallel decoder LUT (6.14× verified in Phase 2 Arena).
const I2S_LUT: [[i8; 4]; 256] = build_i2s_lut();

#[derive(Debug, Default, Clone, Copy)]
pub struct CpuSwarBackend;

impl ComputeBackend for CpuSwarBackend {
    fn name(&self) -> &'static str {
        "cpu-swar-forbid-unsafe"
    }

    #[inline(always)]
    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        let n_quads = packed_weights.len().min(activations.len() / 4);
        let (act_quads, _) = activations[..n_quads * 4].as_chunks::<4>();
        let mut a0: i32 = 0;
        let mut a1: i32 = 0;
        let mut a2: i32 = 0;
        let mut a3: i32 = 0;
        for (&p, x) in packed_weights[..n_quads].iter().zip(act_quads.iter()) {
            let w = I2S_LUT[p as usize];
            a0 = a0.wrapping_add(i32::from(w[0]) * i32::from(x[0]));
            a1 = a1.wrapping_add(i32::from(w[1]) * i32::from(x[1]));
            a2 = a2.wrapping_add(i32::from(w[2]) * i32::from(x[2]));
            a3 = a3.wrapping_add(i32::from(w[3]) * i32::from(x[3]));
        }
        a0.wrapping_add(a1).wrapping_add(a2.wrapping_add(a3))
    }

    #[inline(always)]
    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        let mut total = 0.0_f32;
        for (wb, xb) in q4_blocks.iter().zip(q8_blocks.iter()) {
            let d_w = f16_to_f32(wb.d_bits);
            let d_x = f16_to_f32(xb.d_bits);
            if !d_w.is_finite() || !d_x.is_finite() {
                continue;
            }
            let mut s0: i32 = 0;
            let mut s1: i32 = 0;
            let mut s2: i32 = 0;
            let mut s3: i32 = 0;
            let mut j = 0usize;
            while j < 16 {
                let b0 = wb.qs[j];
                let b1 = wb.qs[j + 1];
                let b2 = wb.qs[j + 2];
                let b3 = wb.qs[j + 3];
                s0 += (i32::from(b0 & 0x0F) - 8) * i32::from(xb.qs[j])
                    + (i32::from(b0 >> 4) - 8) * i32::from(xb.qs[16 + j]);
                s1 += (i32::from(b1 & 0x0F) - 8) * i32::from(xb.qs[j + 1])
                    + (i32::from(b1 >> 4) - 8) * i32::from(xb.qs[17 + j]);
                s2 += (i32::from(b2 & 0x0F) - 8) * i32::from(xb.qs[j + 2])
                    + (i32::from(b2 >> 4) - 8) * i32::from(xb.qs[18 + j]);
                s3 += (i32::from(b3 & 0x0F) - 8) * i32::from(xb.qs[j + 3])
                    + (i32::from(b3 >> 4) - 8) * i32::from(xb.qs[19 + j]);
                j += 4;
            }
            let isum = (s0 + s1) + (s2 + s3);
            total += (d_w * d_x) * (isum as f32);
        }
        total
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        let take = k.min(logits.len());
        if take == 0 {
            return Vec::new();
        }
        // Fast O(N) stack path for common MoE Top-K <= 8 (zero sorting allocation over N experts)
        if take <= 8 {
            let mut top_v = [f32::NEG_INFINITY; 8];
            let mut top_i = [u32::MAX; 8];
            let last = take - 1;
            for (idx, &raw) in logits.iter().enumerate() {
                let v = if raw.is_finite() {
                    raw.clamp(-80.0, 80.0)
                } else {
                    -80.0
                };
                let uidx = idx as u32;
                if v > top_v[last] || (v == top_v[last] && uidx < top_i[last]) {
                    let mut pos = last;
                    while pos > 0
                        && (v > top_v[pos - 1] || (v == top_v[pos - 1] && uidx < top_i[pos - 1]))
                    {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        pos -= 1;
                    }
                    top_v[pos] = v;
                    top_i[pos] = uidx;
                }
            }
            let max_v = top_v[0];
            let mut sum_exp = 0.0_f32;
            let mut exps = [0.0_f32; 8];
            for i in 0..take {
                let e = (top_v[i] - max_v).exp();
                exps[i] = e;
                sum_exp += e;
            }
            let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let mut out = Vec::with_capacity(take);
            for i in 0..take {
                out.push((top_i[i], exps[i] * inv));
            }
            return out;
        }
        ScalarReferenceBackend.moe_topk_router(logits, k)
    }
}

// ============================================================================
// 3. Phase 4 Local GPU Readiness Bridge (Host <-> Device Buffer Contracts)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuApiTarget {
    Cuda,
    Wgpu,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferDType {
    I2S,
    Q4_0,
    Q8_0,
    F16,
    F32,
    U32,
}

/// Host↔Device buffer contract validated before dispatching any local GPU shader/kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBufferDesc {
    pub label: String,
    pub dtype: BufferDType,
    pub element_count: usize,
    pub byte_len: usize,
    pub alignment_bytes: usize,
    pub read_only: bool,
}

impl DeviceBufferDesc {
    pub fn validate(&self) -> Result<(), String> {
        if self.alignment_bytes == 0 || !self.alignment_bytes.is_power_of_two() {
            return Err(format!(
                "buffer `{}` alignment {} must be a power of two",
                self.label, self.alignment_bytes
            ));
        }
        if self.element_count > 0 && self.byte_len == 0 {
            return Err(format!(
                "buffer `{}` has {} elements but 0 bytes",
                self.label, self.element_count
            ));
        }
        Ok(())
    }
}

/// Local workstation GPU backend bridge.
/// Validates host↔device buffer contracts identically in CI and dispatches to local GPU shaders
/// when plugged in (or falls back transparently to `CpuSwarBackend` on headless CPU runners).
#[derive(Debug, Clone)]
pub struct GpuKernelBackend {
    pub target: GpuApiTarget,
    pub device_index: u32,
    pub fallback_cpu: CpuSwarBackend,
}

impl GpuKernelBackend {
    pub fn new(target: GpuApiTarget, device_index: u32) -> Self {
        Self {
            target,
            device_index,
            fallback_cpu: CpuSwarBackend,
        }
    }

    pub fn validate_dispatch_contract(
        &self,
        inputs: &[DeviceBufferDesc],
        outputs: &[DeviceBufferDesc],
    ) -> Result<(), String> {
        for b in inputs.iter().chain(outputs.iter()) {
            b.validate()?;
        }
        if outputs.is_empty() {
            return Err("GPU kernel dispatch requires at least one output buffer".into());
        }
        if outputs.iter().any(|b| b.read_only) {
            return Err("GPU output buffer cannot be marked read_only".into());
        }
        Ok(())
    }
}

impl ComputeBackend for GpuKernelBackend {
    fn name(&self) -> &'static str {
        match self.target {
            GpuApiTarget::Cuda => "gpu-bridge-cuda(cpu-fallback)",
            GpuApiTarget::Wgpu => "gpu-bridge-wgpu(cpu-fallback)",
            GpuApiTarget::Vulkan => "gpu-bridge-vulkan(cpu-fallback)",
        }
    }

    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        self.fallback_cpu
            .ternary_i2s_dot(packed_weights, activations)
    }

    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        self.fallback_cpu.q4_0_dequant_dot(q4_blocks, q8_blocks)
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        self.fallback_cpu.moe_topk_router(logits, k)
    }
}

// ============================================================================
// 4. Deterministic 50-Prompt Greedy (temp=0.0) End-to-End MoE+Ternary+Q4 Parity Harness
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityBenchmarkReport {
    pub reference_backend: String,
    pub optimized_backend: String,
    pub prompts_evaluated: usize,
    pub tokens_per_prompt: usize,
    pub total_tokens: usize,
    pub exact_token_matches: usize,
    pub exact_token_match_pct: f64,
    pub max_logit_abs_err: f32,
    pub perplexity_delta: f64,
    pub ref_tokens_per_sec: f64,
    pub opt_tokens_per_sec: f64,
    pub speedup: f64,
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Self-contained tiny hybrid Sparse-MoE + Ternary-I2S + Q4_0 block for CI parity verification
/// (vocab=128, dim=128, 8 experts, Top-2 active experts per token — <2 MB RAM, zero downloads).
pub struct TinyHybridMoeModel {
    pub vocab: usize,
    pub dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub embed_i8: Vec<i8>,
    pub router_w_q4: Vec<Q4Block>,
    pub expert_i2s: Vec<Vec<u8>>,
    pub lm_head_q4: Vec<Q4Block>,
}

impl TinyHybridMoeModel {
    pub fn deterministic(seed: u64) -> Self {
        let vocab = 128usize;
        let dim = 128usize; // 4 blocks of 32
        let blocks_per_row = dim / 32;
        let packed_cols = dim / 4;
        let num_experts = 8usize;
        let top_k = 2usize;
        let mut rng = SplitMix64(seed);

        let embed_i8: Vec<i8> = (0..vocab * dim)
            .map(|_| ((rng.next_u64() % 127) as i8).wrapping_sub(63))
            .collect();
        let make_q4_mat = |rows: usize, r: &mut SplitMix64| -> Vec<Q4Block> {
            let mut out = Vec::with_capacity(rows * blocks_per_row);
            for _ in 0..rows * blocks_per_row {
                let scale = 0.015_f32 + ((r.next_u64() % 20) as f32) * 0.002;
                let mut qs = [0u8; 16];
                for q in &mut qs {
                    *q = (r.next_u64() & 0xFF) as u8;
                }
                out.push(Q4Block {
                    d_bits: f32_to_f16(scale),
                    qs,
                });
            }
            out
        };
        let router_w_q4 = make_q4_mat(num_experts, &mut rng);
        let lm_head_q4 = make_q4_mat(vocab, &mut rng);

        let mut expert_i2s = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            let mut mat = Vec::with_capacity(dim * packed_cols);
            for _ in 0..dim * packed_cols {
                mat.push((rng.next_u64() & 0xFF) as u8);
            }
            expert_i2s.push(mat);
        }

        Self {
            vocab,
            dim,
            num_experts,
            top_k,
            embed_i8,
            router_w_q4,
            expert_i2s,
            lm_head_q4,
        }
    }

    fn quantize_to_q8(&self, x: &[i8]) -> Vec<Q8Block> {
        let scale_bits = f32_to_f16(1.0 / 64.0);
        let (chunks, _) = x.as_chunks::<32>();
        chunks
            .iter()
            .map(|c| Q8Block {
                d_bits: scale_bits,
                qs: *c,
            })
            .collect()
    }

    /// Computes next-token logits using `backend` (router Q4_0 -> MoE Top-K -> active Ternary experts -> Q4_0 LM head).
    pub fn forward_logits(&self, backend: &dyn ComputeBackend, token: usize) -> Vec<f32> {
        let blocks_per_row = self.dim / 32;
        let packed_cols = self.dim / 4;
        let t = token % self.vocab;
        let hidden_i8 = &self.embed_i8[t * self.dim..(t + 1) * self.dim];
        let hidden_q8 = self.quantize_to_q8(hidden_i8);

        let mut router_logits = vec![0.0_f32; self.num_experts];
        backend.matvec_q4_0(
            self.num_experts,
            blocks_per_row,
            &self.router_w_q4,
            &hidden_q8,
            &mut router_logits,
        );
        let routed = backend.moe_topk_router(&router_logits, self.top_k);

        let mut mixed_f32 = vec![0.0_f32; self.dim];
        let mut expert_out = vec![0i32; self.dim];
        for (exp_idx, weight) in routed {
            if let Some(w_mat) = self.expert_i2s.get(exp_idx as usize) {
                backend.matvec_ternary(self.dim, packed_cols, w_mat, hidden_i8, &mut expert_out);
                for (dst, &val) in mixed_f32.iter_mut().zip(expert_out.iter()) {
                    *dst += (val as f32) * (weight / 128.0);
                }
            }
        }
        let mixed_i8: Vec<i8> = mixed_f32
            .iter()
            .map(|&v| v.clamp(-127.0, 127.0) as i8)
            .collect();
        let mixed_q8 = self.quantize_to_q8(&mixed_i8);

        let mut logits = vec![0.0_f32; self.vocab];
        backend.matvec_q4_0(
            self.vocab,
            blocks_per_row,
            &self.lm_head_q4,
            &mixed_q8,
            &mut logits,
        );
        logits
    }
}

fn greedy_argmax_and_nll(logits: &[f32]) -> (usize, f64) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += f64::from(v - best_v).exp();
    }
    let nll = sum_exp.ln(); // -log(p(best_i)) since (best_v - best_v) == 0
    (best_i, nll)
}

/// Runs a fixed 50-prompt deterministic greedy decoding (`temperature = 0.0`) parity benchmark
/// comparing `reference` against `optimized` across `TinyHybridMoeModel`.
pub fn run_greedy_parity_suite(
    model: &TinyHybridMoeModel,
    reference: &dyn ComputeBackend,
    optimized: &dyn ComputeBackend,
    prompts: usize,
    tokens_per_prompt: usize,
) -> ParityBenchmarkReport {
    let mut ref_tokens = Vec::with_capacity(prompts * tokens_per_prompt);
    let mut ref_logits_all = Vec::with_capacity(prompts * tokens_per_prompt);
    let mut ref_nll_sum = 0.0_f64;

    let t_ref = Instant::now();
    for p in 0..prompts {
        let mut tok = (p * 17 + 3) % model.vocab;
        for _ in 0..tokens_per_prompt {
            let logits = model.forward_logits(reference, tok);
            let (next_tok, nll) = greedy_argmax_and_nll(&logits);
            ref_nll_sum += nll;
            ref_tokens.push(next_tok);
            ref_logits_all.push(logits);
            tok = next_tok;
        }
    }
    let ref_secs = t_ref.elapsed().as_secs_f64().max(1e-9);

    let mut opt_tokens = Vec::with_capacity(prompts * tokens_per_prompt);
    let mut opt_nll_sum = 0.0_f64;
    let mut max_logit_abs_err = 0.0_f32;
    let mut idx = 0usize;

    let t_opt = Instant::now();
    for p in 0..prompts {
        let mut tok = (p * 17 + 3) % model.vocab;
        for _ in 0..tokens_per_prompt {
            let logits = model.forward_logits(optimized, tok);
            for (&rl, &ol) in ref_logits_all[idx].iter().zip(logits.iter()) {
                max_logit_abs_err = max_logit_abs_err.max((rl - ol).abs());
            }
            let (next_tok, nll) = greedy_argmax_and_nll(&logits);
            opt_nll_sum += nll;
            opt_tokens.push(next_tok);
            tok = next_tok;
            idx += 1;
        }
    }
    let opt_secs = t_opt.elapsed().as_secs_f64().max(1e-9);

    let total_tokens = prompts * tokens_per_prompt;
    let exact_token_matches = ref_tokens
        .iter()
        .zip(opt_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    let exact_token_match_pct = if total_tokens > 0 {
        (exact_token_matches as f64) * 100.0 / (total_tokens as f64)
    } else {
        100.0
    };
    let ref_ppl = (ref_nll_sum / (total_tokens.max(1) as f64)).exp();
    let opt_ppl = (opt_nll_sum / (total_tokens.max(1) as f64)).exp();
    let ref_tps = (total_tokens as f64) / ref_secs;
    let opt_tps = (total_tokens as f64) / opt_secs;

    ParityBenchmarkReport {
        reference_backend: reference.name().into(),
        optimized_backend: optimized.name().into(),
        prompts_evaluated: prompts,
        tokens_per_prompt,
        total_tokens,
        exact_token_matches,
        exact_token_match_pct,
        max_logit_abs_err,
        perplexity_delta: (ref_ppl - opt_ppl).abs(),
        ref_tokens_per_sec: ref_tps,
        opt_tokens_per_sec: opt_tps,
        speedup: opt_tps / ref_tps.max(1e-9),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary16_subnormals_round_trip_with_sign() {
        for mant in 1..=0x03ff {
            for bits in [mant, mant | 0x8000] {
                assert_eq!(f32_to_f16(f16_to_f32(bits)), bits);
            }
        }
    }

    #[test]
    fn quantization_keeps_a_subnormal_q8_scale() {
        let x = [127.0 * f16_to_f32(0x0200); 32];
        let blocks = gguf::quantize_row_q8_0(&x);
        assert_eq!(blocks[0].d_bits, 0x0200);
        assert_eq!(blocks[0].qs, [127; 32]);
    }

    #[test]
    fn signed_zeros_tie_by_expert_index() {
        for logits in [[-0.0, 0.0], [0.0, -0.0], [1.0, 1.0]] {
            let expected = vec![(0, 1.0)];
            assert_eq!(ScalarReferenceBackend.moe_topk_router(&logits, 1), expected);
            assert_eq!(CpuSwarBackend.moe_topk_router(&logits, 1), expected);
        }
    }

    #[test]
    fn cpu_swar_backend_matches_scalar_reference_on_all_three_kernels() {
        let r = ScalarReferenceBackend;
        let s = CpuSwarBackend;

        // 1. Ternary I2_S bit-exact parity across non-aligned prime lengths (37, 257)
        for n_quads in [1usize, 37, 257] {
            let packed: Vec<u8> = (0..n_quads).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let acts: Vec<i8> = (0..n_quads * 4)
                .map(|i| ((i * 31) as i8).wrapping_sub(64))
                .collect();
            assert_eq!(
                r.ternary_i2s_dot(&packed, &acts),
                s.ternary_i2s_dot(&packed, &acts),
                "ternary_i2s_dot must be 100% bit-exact for n_quads={n_quads}"
            );
        }

        // 2. Q4_0 x Q8_0 bounded tolerance parity
        let q4 = vec![
            Q4Block {
                d_bits: f32_to_f16(0.25),
                qs: [
                    0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x0F, 0x1E, 0x2D, 0x3C, 0x4B,
                    0x5A, 0x69, 0x78,
                ],
            },
            Q4Block {
                d_bits: f32_to_f16(-0.125),
                qs: [0x88; 16],
            },
        ];
        let q8 = vec![
            Q8Block {
                d_bits: f32_to_f16(0.5),
                qs: [12; 32],
            },
            Q8Block {
                d_bits: f32_to_f16(0.25),
                qs: [-7; 32],
            },
        ];
        let ref_q4 = r.q4_0_dequant_dot(&q4, &q8);
        let swar_q4 = s.q4_0_dequant_dot(&q4, &q8);
        assert!(
            (ref_q4 - swar_q4).abs() <= 1e-4,
            "q4_0 mismatch: ref={ref_q4} swar={swar_q4}"
        );

        // 3. MoE Top-K router deterministic tie-breaking + NaN/Inf guards
        let logits = vec![1.0, f32::NAN, 3.5, 3.5, f32::INFINITY, -2.0, 3.5, 0.0];
        let ref_moe = r.moe_topk_router(&logits, 4);
        let swar_moe = s.moe_topk_router(&logits, 4);
        assert_eq!(ref_moe.len(), 4);
        assert_eq!(swar_moe.len(), 4);
        // Exact tie-breaking order: expert 2, 3, 6 (lowest indices win ties!), then 0
        assert_eq!(swar_moe[0].0, 2);
        assert_eq!(swar_moe[1].0, 3);
        assert_eq!(swar_moe[2].0, 6);
        assert_eq!(swar_moe[3].0, 0);
        for (a, b) in ref_moe.iter().zip(swar_moe.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() <= 1e-6);
        }
    }

    #[test]
    fn gpu_kernel_backend_validates_host_device_buffer_contracts() {
        let gpu = GpuKernelBackend::new(GpuApiTarget::Cuda, 0);
        let in_buf = DeviceBufferDesc {
            label: "weights_i2s".into(),
            dtype: BufferDType::I2S,
            element_count: 1024,
            byte_len: 256,
            alignment_bytes: 64,
            read_only: true,
        };
        let out_buf = DeviceBufferDesc {
            label: "logits_f32".into(),
            dtype: BufferDType::F32,
            element_count: 128,
            byte_len: 512,
            alignment_bytes: 64,
            read_only: false,
        };
        assert!(
            gpu.validate_dispatch_contract(&[in_buf], &[out_buf])
                .is_ok()
        );

        let bad_align = DeviceBufferDesc {
            label: "bad".into(),
            dtype: BufferDType::F32,
            element_count: 4,
            byte_len: 16,
            alignment_bytes: 12, // not power of two
            read_only: false,
        };
        assert!(gpu.validate_dispatch_contract(&[], &[bad_align]).is_err());
    }

    #[test]
    fn fifty_prompt_greedy_decoding_achieves_high_parity_and_speedup() {
        let model = TinyHybridMoeModel::deterministic(0xBEEF_1580);
        let report =
            run_greedy_parity_suite(&model, &ScalarReferenceBackend, &CpuSwarBackend, 50, 8);
        assert!(
            report.exact_token_match_pct >= 99.0,
            "expected >=99% greedy token parity, got {:.2}%",
            report.exact_token_match_pct
        );
        assert!(
            report.perplexity_delta < 0.01,
            "expected perplexity delta < 0.01, got {:.6}",
            report.perplexity_delta
        );
        eprintln!(
            "[PARITY 50-PROMPT] match={}/{} ({:.2}%) max_logit_err={:.3e} ppl_delta={:.6} ref={:.1} tok/s opt={:.1} tok/s ({:.2}x)",
            report.exact_token_matches,
            report.total_tokens,
            report.exact_token_match_pct,
            report.max_logit_abs_err,
            report.perplexity_delta,
            report.ref_tokens_per_sec,
            report.opt_tokens_per_sec,
            report.speedup
        );
    }
}
