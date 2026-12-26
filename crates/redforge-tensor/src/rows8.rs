//! `Q4_0 × Q8_0` and `Q8_0 × Q8_0` for eight consecutive rows at a time. Bit-identical results.
//!
//! **Bottleneck.** The one-row kernels spend most of their time outside the multiplications: two
//! branches per block to convert an `f16` scale, and one `f32` addition per block that has to
//! wait for the previous one, because the order of the additions fixes the result.
//!
//! **What changes.** The work of a group of eight rows is split into plain loops that LLVM turns
//! into SIMD on any target, with no target features and no `unsafe`:
//! 1. split the nibbles of one row into bytes (once, however many inputs there are);
//! 2. one integer sum per block (`i16 × i16` pairs added in `i32`);
//! 3. for each block, scale and add the eight rows side by side.
//!
//! Step 3 keeps, for every row, the additions of [`crate::CpuSwarBackend`] in the same order, so
//! the rounding is the same; the eight rows only share the instruction. Scales are converted
//! without branches, which is exact for every finite `f16`; a group that has a scale that is not
//! finite goes through the one-row kernel.

use crate::{ComputeBackend, CpuSwarBackend, Q4Block, Q8Block, q8_0_row_dot};

const LANES: usize = 8;
const Q8_BYTES: usize = 34;

/// Exact for zeros, subnormals and normals; wrong for infinities and NaN.
#[inline(always)]
fn finite_f16(h: u16) -> f32 {
    const TWO_112: f32 = f32::from_bits((112 + 127) << 23);
    let h = u32::from(h);
    f32::from_bits(((h & 0x7FFF) << 13) | ((h & 0x8000) << 16)) * TWO_112
}

#[inline(always)]
fn is_finite_f16(h: u16) -> bool {
    h & 0x7C00 != 0x7C00
}

/// Inputs reshaped once per call: `n` inputs of `bpr` blocks, back to back.
struct Inputs {
    scale: Vec<f32>,
    /// `8 · Σ q` of each block, the zero point of the nibbles.
    zero: Vec<i32>,
    wide: Vec<[i16; 32]>,
    finite: bool,
}

impl Inputs {
    fn new(xqs: &[Q8Block], nibbles: bool) -> Self {
        Self {
            scale: xqs.iter().map(|b| finite_f16(b.d_bits)).collect(),
            zero: xqs
                .iter()
                .map(|b| {
                    if nibbles {
                        8 * b.qs.iter().map(|q| i32::from(*q)).sum::<i32>()
                    } else {
                        0
                    }
                })
                .collect(),
            wide: xqs.iter().map(|b| b.qs.map(i16::from)).collect(),
            finite: xqs.iter().all(|b| is_finite_f16(b.d_bits)),
        }
    }
}

// Kept apart from the caller: merged into one loop, LLVM picks a slower shape.
#[inline(never)]
fn split_nibbles(row: &[Q4Block], out: &mut [[i8; 32]]) {
    for (b, o) in row.iter().zip(out) {
        let (lo, hi) = o.split_at_mut(16);
        for (o, q) in lo.iter_mut().zip(&b.qs) {
            *o = (q & 15) as i8;
        }
        for (o, q) in hi.iter_mut().zip(&b.qs) {
            *o = (q >> 4) as i8;
        }
    }
}

#[inline(always)]
fn block_dot(w: &[i8; 32], x: &[i16; 32]) -> i32 {
    let mut s = 0i32;
    for (a, b) in w.iter().zip(x) {
        s += i32::from(i16::from(*a)) * i32::from(*b);
    }
    s
}

#[inline(never)]
fn block_dots(w: &[[i8; 32]], x: &[[i16; 32]], sums: &mut [i32]) {
    for ((w, x), s) in w.iter().zip(x).zip(sums) {
        *s = block_dot(w, x);
    }
}

#[inline(never)]
fn add_lanes(
    sums: &[[i32; LANES]],
    scales: &[[f32; LANES]],
    x_scale: &[f32],
    zero: &[i32],
) -> [f32; LANES] {
    let mut total = [0.0f32; LANES];
    for (((s, d), dx), z) in sums.iter().zip(scales).zip(x_scale).zip(zero) {
        for r in 0..LANES {
            total[r] += (d[r] * dx) * (s[r] - z) as f32;
        }
    }
    total
}

/// `rows` rows of `bpr` blocks against `n` inputs, `out[row * n + input]`. `load(row, bytes,
/// scales)` unpacks a row into signed bytes and `f16` scales; `one(row, input)` is the reference
/// kernel for the groups that the fast path can't take.
fn run(
    bpr: usize,
    n: usize,
    x: &Inputs,
    out: &mut [f32],
    load: impl Fn(usize, &mut [[i8; 32]], &mut [u16]),
    one: impl Fn(usize, usize) -> f32,
) {
    if n == 0 || bpr == 0 {
        out.fill(0.0);
        return;
    }
    let mut bytes = vec![[0i8; 32]; bpr];
    let mut bits = vec![0u16; bpr];
    let mut dots = vec![0i32; bpr];
    let mut scales = vec![[0.0f32; LANES]; bpr];
    let mut sums = vec![[0i32; LANES]; bpr * n];
    for (g, group) in out.chunks_mut(LANES * n).enumerate() {
        let rows = group.len() / n;
        let mut finite = x.finite;
        for r in 0..LANES {
            if r >= rows {
                // Missing rows of the last group: zero scales, results not read.
                scales.iter_mut().for_each(|d| d[r] = 0.0);
                continue;
            }
            load(g * LANES + r, &mut bytes, &mut bits);
            finite &= bits.iter().all(|h| is_finite_f16(*h));
            for (d, h) in scales.iter_mut().zip(&bits) {
                d[r] = finite_f16(*h);
            }
            for (x, sums) in x.wide.chunks(bpr).zip(sums.chunks_mut(bpr)) {
                block_dots(&bytes, x, &mut dots);
                for (s, v) in sums.iter_mut().zip(&dots) {
                    s[r] = *v;
                }
            }
        }
        for p in 0..n {
            let at = p * bpr..(p + 1) * bpr;
            let total = add_lanes(
                &sums[at.clone()],
                &scales,
                &x.scale[at.clone()],
                &x.zero[at],
            );
            for (r, t) in total.iter().enumerate().take(rows) {
                group[r * n + p] = if finite { *t } else { one(g * LANES + r, p) };
            }
        }
    }
}

/// Eight rows at a time; the same bits as [`CpuSwarBackend`].
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuRows8Backend;

impl ComputeBackend for CpuRows8Backend {
    fn name(&self) -> &'static str {
        "cpu-rows8"
    }

    fn ternary_i2s_dot(&self, packed_weights: &[u8], activations: &[i8]) -> i32 {
        CpuSwarBackend.ternary_i2s_dot(packed_weights, activations)
    }

    fn q4_0_dequant_dot(&self, q4_blocks: &[Q4Block], q8_blocks: &[Q8Block]) -> f32 {
        CpuSwarBackend.q4_0_dequant_dot(q4_blocks, q8_blocks)
    }

    fn q4_0_rows(&self, q4_blocks: &[Q4Block], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        let row = |r: usize| &q4_blocks[r * bpr..(r + 1) * bpr];
        run(
            bpr,
            n,
            &Inputs::new(xqs, true),
            out,
            |r, bytes, bits| {
                split_nibbles(row(r), bytes);
                for (h, b) in bits.iter_mut().zip(row(r)) {
                    *h = b.d_bits;
                }
            },
            |r, p| CpuSwarBackend.q4_0_dequant_dot(row(r), &xqs[p * bpr..(p + 1) * bpr]),
        );
    }

    fn q8_0_rows(&self, raw: &[u8], xqs: &[Q8Block], n: usize, out: &mut [f32]) {
        let bpr = xqs.len() / n.max(1);
        let row = |r: usize| &raw[r * bpr * Q8_BYTES..(r + 1) * bpr * Q8_BYTES];
        run(
            bpr,
            n,
            &Inputs::new(xqs, false),
            out,
            |r, bytes, bits| {
                for ((b, o), h) in row(r).as_chunks::<Q8_BYTES>().0.iter().zip(bytes).zip(bits) {
                    *h = u16::from_le_bytes([b[0], b[1]]);
                    for (o, q) in o.iter_mut().zip(&b[2..]) {
                        *o = *q as i8;
                    }
                }
            },
            |r, p| q8_0_row_dot(row(r), &xqs[p * bpr..(p + 1) * bpr]),
        );
    }

    fn moe_topk_router(&self, logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        CpuSwarBackend.moe_topk_router(logits, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16_to_f32;

    #[test]
    fn branchless_f16_conversion_is_exact_for_every_finite_value() {
        for h in 0..=u16::MAX {
            if is_finite_f16(h) {
                assert_eq!(finite_f16(h).to_bits(), f16_to_f32(h).to_bits(), "{h:#x}");
            } else {
                assert!(!f16_to_f32(h).is_finite());
            }
        }
    }

    #[test]
    fn groups_of_rows_equal_the_one_row_kernels_bit_for_bit() {
        let mut s = 0x0DDB_1A5E_5BAD_5EEDu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        // Row counts around the group size, one and several inputs, short and long rows.
        for (rows, bpr, n) in [
            (1usize, 1usize, 1usize),
            (7, 2, 1),
            (8, 28, 3),
            (9, 28, 1),
            (17, 5, 4),
            (40, 152, 2),
        ] {
            for case in 0..5 {
                // 0 and 1: extreme digits; 3: any f16, infinities and NaN included; 4: tiny scales.
                let mut scale = |base: u16| match case {
                    3 => next() as u16,
                    4 => next() as u16 & 0x83FF,
                    _ => base | (next() as u16 & 0x83FF),
                };
                let d4: Vec<u16> = (0..rows * bpr).map(|_| scale(0x2C00)).collect();
                let dx: Vec<u16> = (0..n * bpr).map(|_| scale(0x3000) & 0x7FFF).collect();
                let q4: Vec<Q4Block> = d4
                    .iter()
                    .map(|d| Q4Block {
                        d_bits: *d,
                        qs: std::array::from_fn(|_| match case {
                            0 => 0xFF,
                            1 => 0x00,
                            _ => next() as u8,
                        }),
                    })
                    .collect();
                let x: Vec<Q8Block> = dx
                    .iter()
                    .map(|d| Q8Block {
                        d_bits: *d,
                        qs: std::array::from_fn(|_| match case {
                            0 | 1 => -128,
                            _ => next() as i8,
                        }),
                    })
                    .collect();
                let raw: Vec<u8> = d4
                    .iter()
                    .flat_map(|d| {
                        let d = d.to_le_bytes();
                        let q: [u8; 32] = std::array::from_fn(|_| match case {
                            0 => 0x80,
                            1 => 0x7F,
                            _ => next() as u8,
                        });
                        d.into_iter().chain(q)
                    })
                    .collect();
                let (mut a, mut b) = (vec![1f32; rows * n], vec![2f32; rows * n]);
                let check = |what: &str, a: &[f32], b: &[f32]| {
                    for (i, (x, y)) in a.iter().zip(b).enumerate() {
                        // Two NaN count as equal: their payload has no meaning.
                        assert!(
                            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                            "{what} rows={rows} bpr={bpr} n={n} case={case} at {i}: {x} vs {y}"
                        );
                    }
                };
                CpuSwarBackend.q4_0_rows(&q4, &x, n, &mut a);
                CpuRows8Backend.q4_0_rows(&q4, &x, n, &mut b);
                check("q4_0", &a, &b);
                CpuSwarBackend.q8_0_rows(&raw, &x, n, &mut a);
                CpuRows8Backend.q8_0_rows(&raw, &x, n, &mut b);
                check("q8_0", &a, &b);
            }
        }
    }

    #[test]
    fn empty_shapes_do_nothing_or_zero() {
        CpuRows8Backend.q4_0_rows(&[], &[], 1, &mut []);
        let mut out = [5.0f32; 3];
        CpuRows8Backend.q8_0_rows(&[], &[], 1, &mut out);
        assert_eq!(out, [0.0; 3]);
    }
}
