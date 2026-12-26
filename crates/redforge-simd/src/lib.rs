//! Optional `Q4_0 × Q8_0` and `Q8_0 × Q8_0` kernels with AVX2, bit-identical to
//! [`redforge_tensor::CpuSwarBackend`].
//!
//! This is the only crate of the workspace with `unsafe` code, and no other crate depends on it:
//! who does not add it does not compile it. Rust asks for `unsafe` to enter a function that needs
//! a CPU feature and to load from a pointer; every use is in this crate and says why it is sound.
//!
//! ```
//! let kernel = redforge_simd::fastest();
//! println!("{}", kernel.name());
//! ```
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

use redforge_tensor::rows8::CpuRows8Backend;
use redforge_tensor::{ComputeBackend, Q4Block, Q8Block};

#[cfg(target_arch = "x86_64")]
mod avx2;

const LANES: usize = 8;
const Q8_BYTES: usize = 34;

/// Eight rows at a time with AVX2. It can only be made by [`Self::detect`], so holding one means
/// that the CPU has the instructions.
#[derive(Debug, Clone, Copy)]
pub struct CpuAvx2Backend {
    _detected: (),
}

impl CpuAvx2Backend {
    /// `None` when this CPU or target can't run it.
    pub fn detect() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return Some(Self { _detected: () });
        }
        None
    }
}

/// The AVX2 kernels when this CPU has them, and the safe eight-row kernels otherwise.
pub fn fastest() -> &'static dyn ComputeBackend {
    static AVX2: CpuAvx2Backend = CpuAvx2Backend { _detected: () };
    if CpuAvx2Backend::detect().is_some() {
        &AVX2
    } else {
        &CpuRows8Backend
    }
}

/// Runs `fast` on each whole group of eight rows, and `safe` on the last rows and on the groups
/// that `fast` refuses (a scale that is not finite).
fn in_groups(
    n: usize,
    out: &mut [f32],
    mut fast: impl FnMut(usize, &mut [f32]) -> bool,
    safe: impl Fn(usize, &mut [f32]),
) {
    for (g, group) in out.chunks_mut(LANES * n).enumerate() {
        if group.len() < LANES * n || !fast(g * LANES, group) {
            safe(g * LANES, group);
        }
    }
}

impl ComputeBackend for CpuAvx2Backend {
    fn name(&self) -> &'static str {
        "cpu-avx2"
    }

    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        CpuRows8Backend.ternary_i2s_dot(packed_weights, activations)
    }

    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        CpuRows8Backend.q4_0_dequant_dot(q4_blocks, q8_blocks)
    }

    fn q4_0_rows(&self, q4_blocks: &[Q4Block], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        let safe = |r: usize, out: &mut [f32]| {
            let rows = out.len() / n.max(1);
            CpuRows8Backend.q4_0_rows(&q4_blocks[r * bpr..(r + rows) * bpr], xqs, n, out);
        };
        #[cfg(target_arch = "x86_64")]
        if let Some(mut k) = avx2::Kernel::new(xqs, n, 8) {
            let fast = |r: usize, out: &mut [f32]| {
                let rows = &q4_blocks[r * bpr..(r + LANES) * bpr];
                // SAFETY: `self` exists only if `detect` found AVX2 and F16C.
                unsafe { k.q4_group(rows, out) }
            };
            return in_groups(n, out, fast, safe);
        }
        safe(0, out);
    }

    fn q4_0_packed_rows(&self, cells: &[Q4Block], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        #[cfg(target_arch = "x86_64")]
        if let Some(k) = avx2::Kernel::new(xqs, n, 8) {
            for (g, out) in out.chunks_mut(LANES * n).enumerate() {
                let group = &cells[g * LANES * bpr..];
                // SAFETY: `self` exists only if `detect` found AVX2 and F16C.
                if out.len() < LANES * n || !unsafe { k.packed_group(avx2::cells(group), out) } {
                    CpuRows8Backend.q4_0_packed_rows(group, xqs, n, out);
                }
            }
            return;
        }
        CpuRows8Backend.q4_0_packed_rows(cells, xqs, n, out);
    }

    fn q8_0_rows(&self, raw: &[u8], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let rb = xqs.len() / n.max(1) * Q8_BYTES;
        let safe = |r: usize, out: &mut [f32]| {
            let rows = out.len() / n.max(1);
            CpuRows8Backend.q8_0_rows(&raw[r * rb..(r + rows) * rb], xqs, n, out);
        };
        #[cfg(target_arch = "x86_64")]
        if let Some(mut k) = avx2::Kernel::new(xqs, n, 0) {
            let fast = |r: usize, out: &mut [f32]| {
                let rows = raw[r * rb..(r + LANES) * rb].as_chunks().0;
                // SAFETY: `self` exists only if `detect` found AVX2 and F16C.
                unsafe { k.q8_group(rows, out) }
            };
            return in_groups(n, out, fast, safe);
        }
        safe(0, out);
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        CpuRows8Backend.moe_topk_router(logits, k)
    }
}
