//! `Q4_0 × Q8_0` rows with the input widened to `i16` once per call.
//!
//! Hypothesis: the forge is limited by arithmetic, not by memory (about 3 GB/s read per core), so
//! the kernel should give LLVM the shape of an integer SIMD multiply. `nibble · i8` fits `i16`
//! (15 · 128 · 2 = 3840 for the pair that shares a byte), and the `-8` zero point is one
//! subtraction per block, precomputed from the input. The block sum is the same integer as
//! [`crate::CpuSwarBackend`]'s and the `f32` accumulation order is the same, so results are equal
//! bit for bit.

use crate::{ComputeBackend, CpuSwarBackend, Q4Block, Q8Block, f16_to_f32};

/// One `Q8_0` input block ready for [`q4_wide_dot`].
#[derive(Debug, Clone, Copy)]
pub struct WideBlock {
    d: f32,
    zero: i32,
    lo: [i16; 16],
    hi: [i16; 16],
}

pub fn widen(x: &[Q8Block]) -> Vec<WideBlock> {
    x.iter()
        .map(|b| {
            let mut w = WideBlock {
                d: f16_to_f32(b.d_bits),
                zero: 8 * b.qs.iter().map(|q| i32::from(*q)).sum::<i32>(),
                lo: [0; 16],
                hi: [0; 16],
            };
            for j in 0..16 {
                w.lo[j] = i16::from(b.qs[j]);
                w.hi[j] = i16::from(b.qs[16 + j]);
            }
            w
        })
        .collect()
}

#[inline]
pub fn q4_wide_dot(row: &[Q4Block], x: &[WideBlock]) -> f32 {
    let mut total = 0.0f32;
    for (w, b) in row.iter().zip(x) {
        let d_w = f16_to_f32(w.d_bits);
        if !d_w.is_finite() || !b.d.is_finite() {
            continue;
        }
        let mut t = [0i16; 16];
        for j in 0..16 {
            t[j] = i16::from(w.qs[j] & 15) * b.lo[j] + i16::from(w.qs[j] >> 4) * b.hi[j];
        }
        let mut s = 0i32;
        for v in &t {
            s += i32::from(*v);
        }
        total += (d_w * b.d) * (s - b.zero) as f32;
    }
    total
}

/// [`CpuSwarBackend`] with the widened `Q4_0` row kernel. Bit-identical results.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuWideBackend;

impl ComputeBackend for CpuWideBackend {
    fn name(&self) -> &'static str {
        "cpu-wide"
    }

    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        CpuSwarBackend.ternary_i2s_dot(packed_weights, activations)
    }

    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        CpuSwarBackend.q4_0_dequant_dot(q4_blocks, q8_blocks)
    }

    fn q4_0_rows(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block], out: &mut [f32]) {
        let x = widen(q8_blocks);
        let bpr = x.len();
        for (r, o) in out.iter_mut().enumerate() {
            *o = q4_wide_dot(&q4_blocks[r * bpr..(r + 1) * bpr], &x);
        }
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        CpuSwarBackend.moe_topk_router(logits, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_rows_equal_the_swar_kernel_bit_for_bit() {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (rows, bpr) in [(1usize, 1usize), (3, 2), (17, 28), (5, 152)] {
            for case in 0..4 {
                let q4: Vec<Q4Block> = (0..rows * bpr)
                    .map(|_| Q4Block {
                        // case 3 covers every f16, including subnormals, infinities and NaN
                        d_bits: if case == 3 {
                            next() as u16
                        } else {
                            0x2C00 | (next() as u16 & 0x83FF)
                        },
                        qs: std::array::from_fn(|_| match case {
                            0 => 0xFF,
                            1 => 0x00,
                            _ => next() as u8,
                        }),
                    })
                    .collect();
                let q8: Vec<Q8Block> = (0..bpr)
                    .map(|_| Q8Block {
                        d_bits: if case == 3 {
                            next() as u16
                        } else {
                            0x3000 | (next() as u16 & 0x3FF)
                        },
                        qs: std::array::from_fn(|_| match case {
                            0 | 1 => -128,
                            _ => next() as i8,
                        }),
                    })
                    .collect();
                let (mut a, mut b) = (vec![0f32; rows], vec![0f32; rows]);
                CpuSwarBackend.q4_0_rows(&q4, &q8, &mut a);
                CpuWideBackend.q4_0_rows(&q4, &q8, &mut b);
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
        }
    }
}
