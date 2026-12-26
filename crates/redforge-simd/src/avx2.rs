//! One group of eight rows. The sums of each block are integers and exact; the scaled additions of
//! a row keep the order of the one-row kernel, so the rounding is the same.
//!
//! Besides the wider instructions, the kernel asks for the memory some lines ahead: the weights of
//! a layer are read once per token, and the hardware alone brings them too late.

use crate::{LANES, Q8_BYTES};
use redforge_tensor::packed::CELL_BYTES;
use redforge_tensor::{Q4Block, Q8Block, f16_to_f32};
use std::arch::x86_64::*;

/// Blocks of a row whose sums are reduced together.
const STEP: usize = 4;
/// How far ahead the weights are requested, in bytes.
const AHEAD: usize = 4096;

/// The inputs of one call and the space for the sums of a group.
pub struct Kernel<'a> {
    xqs: &'a [Q8Block],
    n: usize,
    bpr: usize,
    x_scale: Vec<f32>,
    /// `zero_point · Σ q` of each input block.
    zero: Vec<i32>,
    /// `sums[input * bpr + block][row]`.
    sums: Vec<[i32; LANES]>,
    /// `scales[block][row]`, as `f16` bits.
    scales: Vec<[u16; LANES]>,
}

/// Hint only: the CPU ignores addresses that it can't read.
#[inline(always)]
fn prefetch<T>(at: &T) {
    let p = std::ptr::from_ref(at).cast::<i8>().wrapping_add(AHEAD);
    // SAFETY: SSE is part of x86-64, and a prefetch never faults nor reads the value.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load16(b: &[u8; 16]) -> __m128i {
    // SAFETY: the reference is valid for 16 bytes and the load has no alignment.
    unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load32(b: &[i8; 32]) -> __m256i {
    // SAFETY: the reference is valid for 32 bytes and the load has no alignment.
    unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
}

/// The nibbles of a block as unsigned bytes, in the order of the input.
#[inline]
#[target_feature(enable = "avx2")]
fn nibbles(b: &Q4Block) -> __m256i {
    let v = load16(&b.qs);
    let both = _mm256_set_m128i(_mm_srli_epi16::<4>(v), v);
    _mm256_and_si256(both, _mm256_set1_epi8(15))
}

#[inline]
#[target_feature(enable = "avx2")]
fn widen(v: __m256i) -> [__m256i; 2] {
    [
        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)),
        _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v)),
    ]
}

/// The sums of the eight lanes of four vectors.
#[inline]
#[target_feature(enable = "avx2")]
fn sum4(v: [__m256i; STEP]) -> [i32; STEP] {
    let s = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    let (lo, hi) = (_mm_cvtsi128_si64(s), _mm_extract_epi64::<1>(s));
    [lo as i32, (lo >> 32) as i32, hi as i32, (hi >> 32) as i32]
}

impl<'a> Kernel<'a> {
    /// `None` when there is nothing to do or an input has a scale that is not finite.
    pub fn new(xqs: &'a [Q8Block], n: usize, zero_point: i32) -> Option<Self> {
        let bpr = xqs.len().checked_div(n)?;
        let x_scale: Vec<f32> = xqs.iter().map(|b| f16_to_f32(b.d_bits)).collect();
        if bpr == 0 || !x_scale.iter().all(|d| d.is_finite()) {
            return None;
        }
        let zero = xqs
            .iter()
            .map(|b| zero_point * b.qs.iter().map(|q| i32::from(*q)).sum::<i32>())
            .collect();
        Some(Self {
            xqs: &xqs[..bpr * n],
            n,
            bpr,
            x_scale,
            zero,
            sums: vec![[0; LANES]; bpr * n],
            scales: vec![[0; LANES]; bpr],
        })
    }

    /// Eight `Q4_0` rows, `out[row * n + input]`. False when a scale of the rows is not finite;
    /// `out` is then not written.
    #[target_feature(enable = "avx2,f16c")]
    pub fn q4_group(&mut self, rows: &[Q4Block], out: &mut [f32]) -> bool {
        let ones = _mm256_set1_epi16(1);
        for (r, row) in rows.chunks_exact(self.bpr).enumerate() {
            for (c, blocks) in row.chunks(STEP).enumerate() {
                let at = c * STEP;
                let mut w = [_mm256_setzero_si256(); STEP];
                for ((w, b), d) in w.iter_mut().zip(blocks).zip(&mut self.scales[at..]) {
                    prefetch(b);
                    *w = nibbles(b);
                    d[r] = b.d_bits;
                }
                for p in 0..self.n {
                    let x = &self.xqs[p * self.bpr + at..][..blocks.len()];
                    let mut v = [_mm256_setzero_si256(); STEP];
                    for ((v, w), x) in v.iter_mut().zip(&w).zip(x) {
                        // Pairs stay below 2 · 15 · 128, so the 16-bit step can't saturate.
                        *v = _mm256_madd_epi16(_mm256_maddubs_epi16(*w, load32(&x.qs)), ones);
                    }
                    let sums = &mut self.sums[p * self.bpr + at..][..blocks.len()];
                    for (s, v) in sums.iter_mut().zip(sum4(v)) {
                        s[r] = v;
                    }
                }
            }
        }
        self.finish(out)
    }

    /// [`Self::q4_group`] for eight raw `Q8_0` rows.
    #[target_feature(enable = "avx2,f16c")]
    pub fn q8_group(&mut self, rows: &[[u8; Q8_BYTES]], out: &mut [f32]) -> bool {
        for (r, row) in rows.chunks_exact(self.bpr).enumerate() {
            for (c, blocks) in row.chunks(STEP).enumerate() {
                let at = c * STEP;
                let mut w = [[_mm256_setzero_si256(); 2]; STEP];
                for ((w, b), d) in w.iter_mut().zip(blocks).zip(&mut self.scales[at..]) {
                    prefetch(b);
                    let [d0, d1, q @ ..] = b;
                    *w = widen(load32(&q.map(|q| q as i8)));
                    d[r] = u16::from_le_bytes([*d0, *d1]);
                }
                for p in 0..self.n {
                    let x = &self.xqs[p * self.bpr + at..][..blocks.len()];
                    let mut v = [_mm256_setzero_si256(); STEP];
                    for ((v, w), x) in v.iter_mut().zip(&w).zip(x) {
                        let x = widen(load32(&x.qs));
                        *v = _mm256_add_epi32(
                            _mm256_madd_epi16(w[0], x[0]),
                            _mm256_madd_epi16(w[1], x[1]),
                        );
                    }
                    let sums = &mut self.sums[p * self.bpr + at..][..blocks.len()];
                    for (s, v) in sums.iter_mut().zip(sum4(v)) {
                        s[r] = v;
                    }
                }
            }
        }
        self.finish(out)
    }

    /// Scales and adds the sums, eight rows side by side.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn finish(&self, out: &mut [f32]) -> bool {
        let infinite = _mm_set1_epi16(0x7C00);
        let mut bad = _mm_setzero_si128();
        for d in &self.scales {
            let e = _mm_and_si128(load_u16(d), infinite);
            bad = _mm_or_si128(bad, _mm_cmpeq_epi16(e, infinite));
        }
        if _mm_movemask_epi8(bad) != 0 {
            return false;
        }
        for p in 0..self.n {
            let at = p * self.bpr..(p + 1) * self.bpr;
            let mut total = _mm256_setzero_ps();
            for (((s, d), dx), z) in self.sums[at.clone()]
                .iter()
                .zip(&self.scales)
                .zip(&self.x_scale[at.clone()])
                .zip(&self.zero[at])
            {
                let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(load_i32(s), _mm256_set1_epi32(*z)));
                let d = _mm256_mul_ps(_mm256_cvtph_ps(load_u16(d)), _mm256_set1_ps(*dx));
                total = _mm256_add_ps(total, _mm256_mul_ps(d, v));
            }
            let mut t = [0.0f32; LANES];
            // SAFETY: `t` is valid for 32 bytes and the store has no alignment.
            unsafe { _mm256_storeu_ps(t.as_mut_ptr(), total) };
            for (row, t) in out.chunks_exact_mut(self.n).zip(t) {
                row[p] = t;
            }
        }
        true
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u16(b: &[u16; LANES]) -> __m128i {
    // SAFETY: the reference is valid for 16 bytes and the load has no alignment.
    unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_i32(b: &[i32; LANES]) -> __m256i {
    // SAFETY: the reference is valid for 32 bytes and the load has no alignment.
    unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
}

/// Inputs that share the reading of the weights of a packed group.
const TOGETHER: usize = 4;

/// 32 bytes of a cell.
#[inline]
#[target_feature(enable = "avx2")]
fn load_cell(c: &[u8; CELL_BYTES], at: usize) -> __m256i {
    let b: Option<&[u8; 32]> = c[at..].first_chunk();
    match b {
        // SAFETY: the reference is valid for 32 bytes and the load has no alignment.
        Some(b) => unsafe { _mm256_loadu_si256(b.as_ptr().cast()) },
        None => _mm256_setzero_si256(),
    }
}

/// The four bytes `at` of an input, repeated for the eight rows.
#[inline]
#[target_feature(enable = "avx2")]
fn four(x: &Q8Block, at: usize) -> __m256i {
    _mm256_set1_epi32(i32::from_le_bytes([
        x.qs[at] as u8,
        x.qs[at + 1] as u8,
        x.qs[at + 2] as u8,
        x.qs[at + 3] as u8,
    ]))
}

impl Kernel<'_> {
    /// Eight rows of a packed group, `out[row * n + input]`. False when a scale of the rows is not
    /// finite; `out` is then not written.
    ///
    /// The nibbles stay unsigned and the zero point is taken out at the end of the block. Then a
    /// 16-bit lane gets eight products pairs of at most `2 · 15 · 128`, 30 720 in total, so a whole
    /// block is added in 16 bits and only its sum is widened.
    #[target_feature(enable = "avx2,f16c")]
    pub fn packed_group(&self, cells: &[[u8; CELL_BYTES]], out: &mut [f32]) -> bool {
        let infinite = _mm_set1_epi16(0x7C00);
        let mut bad = _mm_setzero_si128();
        for cell in &cells[..self.bpr] {
            let e = _mm_and_si128(_mm256_castsi256_si128(load_cell(cell, 0)), infinite);
            bad = _mm_or_si128(bad, _mm_cmpeq_epi16(e, infinite));
        }
        if _mm_movemask_epi8(bad) != 0 {
            return false;
        }
        let mut p = 0;
        while p + TOGETHER <= self.n {
            self.packed::<TOGETHER>(cells, p, out);
            p += TOGETHER;
        }
        while p < self.n {
            self.packed::<1>(cells, p, out);
            p += 1;
        }
        true
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn packed<const N: usize>(&self, cells: &[[u8; CELL_BYTES]], first: usize, out: &mut [f32]) {
        let (low, ones) = (_mm256_set1_epi8(15), _mm256_set1_epi16(1));
        let mut total = [_mm256_setzero_ps(); N];
        let at = |p: usize| (first + p) * self.bpr..(first + p + 1) * self.bpr;
        let x: [&[Q8Block]; N] = std::array::from_fn(|p| &self.xqs[at(p)]);
        let dx: [&[f32]; N] = std::array::from_fn(|p| &self.x_scale[at(p)]);
        let zero: [&[i32]; N] = std::array::from_fn(|p| &self.zero[at(p)]);
        for (b, cell) in cells[..self.bpr].iter().enumerate() {
            if first == 0 {
                // A cell is a little over two cache lines.
                for line in [0, 64, 128] {
                    prefetch(&cell[line]);
                }
            }
            let mut sum = [_mm256_setzero_si256(); N];
            for k in 0..4 {
                let v = load_cell(cell, 16 + 32 * k);
                let lo = _mm256_and_si256(v, low);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), low);
                for (sum, x) in sum.iter_mut().zip(x) {
                    let a = _mm256_maddubs_epi16(lo, four(&x[b], 4 * k));
                    let c = _mm256_maddubs_epi16(hi, four(&x[b], 4 * k + 16));
                    *sum = _mm256_add_epi16(*sum, _mm256_add_epi16(a, c));
                }
            }
            let d = _mm256_cvtph_ps(_mm256_castsi256_si128(load_cell(cell, 0)));
            for p in 0..N {
                let v = _mm256_madd_epi16(sum[p], ones);
                let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(zero[p][b])));
                let d = _mm256_mul_ps(d, _mm256_set1_ps(dx[p][b]));
                total[p] = _mm256_add_ps(total[p], _mm256_mul_ps(d, v));
            }
        }
        for (p, total) in total.into_iter().enumerate() {
            let mut t = [0.0f32; LANES];
            // SAFETY: `t` is valid for 32 bytes and the store has no alignment.
            unsafe { _mm256_storeu_ps(t.as_mut_ptr(), total) };
            for (row, t) in out.chunks_exact_mut(self.n).zip(t) {
                row[first + p] = t;
            }
        }
    }
}

/// A packed group as bytes.
pub fn cells(group: &[Q4Block]) -> &[[u8; CELL_BYTES]] {
    const { assert!(size_of::<[Q4Block; LANES]>() == CELL_BYTES) }
    let (cells, _) = group.as_chunks::<LANES>();
    // SAFETY: eight `repr(C)` blocks have exactly the size of a cell and no padding, any byte is a
    // valid `u8`, and `u8` has no alignment.
    unsafe { std::slice::from_raw_parts(cells.as_ptr().cast(), cells.len()) }
}
