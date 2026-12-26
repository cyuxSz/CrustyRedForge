//! Weight quantizers that write ggml's `Q4_0` / `Q8_0` layouts, and a GGUF writer.
//!
//! Every method here produces the same bytes-per-weight as ggml's own quantizer, so the existing
//! `Q4_0 × Q8_0` kernels run the result unchanged. Nothing is trained: the methods only choose the
//! 4-bit codes and block scales for given weights.
//!
//! Prior art this follows (no novelty is claimed for the pieces):
//! - [`q4_ref`]: ggml's `quantize_row_q4_0_ref` (largest-magnitude element maps to -8).
//! - [`q4_least_squares`]: weighted least-squares scale. ggml's `make_qx_quants` searches a few
//!   scales near the maximum; the exhaustive sweep over rounding breakpoints is the idea behind
//!   llama.cpp's "cumulative search" proposal by compilade.
//! - Weighting by the mean squared activation: llama.cpp's importance matrix (imatrix).
//! - [`solve_rows`]: minimizes the layer's output error with the activation second-moment matrix,
//!   as OBQ/GPTQ do, by coordinate descent as in QuantEase and CDQuant.

use crate::gguf::{GGUF_MAGIC, GgmlType, GgufFile, GgufValue};
use crate::{Q4Block, f16_to_f32};
use std::io::Write;

/// Elements per block.
pub const B: usize = 32;

/// `f32` to IEEE binary16, rounding to nearest even (what F16C and ggml do).
/// `crate::f32_to_f16` truncates and flushes subnormals, so it is not used for weights.
pub fn f16_nearest(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let a = bits & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if a >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if a < 0x3880_0000 {
        // Subnormal result: count of 2^-24 steps.
        return sign | (x.abs() * 16_777_216.0).round_ties_even() as u16;
    }
    let r = a - 0x3800_0000;
    let (mut h, rem) = (r >> 13, r & 0x1FFF);
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// One block as integer codes in `-8..=7` and its (binary16-representable) scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Codes {
    pub q: [i8; B],
    pub d: f32,
}

impl Codes {
    pub fn pack(&self) -> Q4Block {
        let mut qs = [0u8; 16];
        for (j, b) in qs.iter_mut().enumerate() {
            *b = (self.q[j] + 8) as u8 | (((self.q[16 + j] + 8) as u8) << 4);
        }
        Q4Block {
            d_bits: f16_nearest(self.d),
            qs,
        }
    }

    pub fn unpack(b: &Q4Block) -> Self {
        let mut q = [0i8; B];
        for (j, v) in b.qs.iter().enumerate() {
            q[j] = (v & 0x0F) as i8 - 8;
            q[16 + j] = (v >> 4) as i8 - 8;
        }
        Self {
            q,
            d: f16_to_f32(b.d_bits),
        }
    }
}

/// ggml's `quantize_row_q4_0_ref` for one block.
pub fn q4_ref(x: &[f32; B]) -> Q4Block {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = *v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let code = |v: f32| (((v * id + 8.5) as i8).min(15)) as u8;
    let mut qs = [0u8; 16];
    for (j, b) in qs.iter_mut().enumerate() {
        *b = code(x[j]) | (code(x[16 + j]) << 4);
    }
    Q4Block {
        d_bits: f16_nearest(d),
        qs,
    }
}

fn round_codes(x: &[f32; B], d: f32) -> [i8; B] {
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    x.map(|v| (v * id).round().clamp(-8.0, 7.0) as i8)
}

/// Globally optimal scale (either sign) and codes for `min Σ w (x - d q)²`, `q ∈ -8..=7`.
///
/// As `|1/d|` grows from zero, codes change one at a time at known breakpoints. For fixed codes
/// the best `d` is closed form, so sweeping the breakpoints once per sign visits every candidate.
pub fn q4_least_squares(x: &[f32; B], w: &[f32; B]) -> Codes {
    let mut ev = [(0.0f32, 0u8, 0u8); B * 8];
    let mut n = 0;
    for (j, v) in x.iter().enumerate() {
        let a = v.abs();
        if a > 0.0 && a.is_finite() && w[j] > 0.0 {
            for k in 1..=8u8 {
                ev[n] = ((f32::from(k) - 0.5) / a, j as u8, k);
                n += 1;
            }
        }
    }
    if n == 0 {
        return Codes { q: [0; B], d: 0.0 };
    }
    let ev = &mut ev[..n];
    ev.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut best_gain, mut best_d) = (0.0f64, 0.0f64);
    for sign in [1.0f32, -1.0] {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for &(_, j, k) in ev.iter() {
            let j = usize::from(j);
            // Level 8 exists only on the negative side of the code range.
            if k == 8 && x[j] * sign > 0.0 {
                continue;
            }
            let wj = f64::from(w[j]);
            num += wj * f64::from(x[j].abs());
            den += wj * f64::from(2 * u32::from(k) - 1);
            if num * num > best_gain * den {
                best_gain = num * num / den;
                best_d = num / den * f64::from(sign);
            }
        }
    }
    let d = f16_to_f32(f16_nearest(best_d as f32));
    Codes {
        q: round_codes(x, d),
        d,
    }
}

/// Weighted squared error of a block.
pub fn block_error(x: &[f32; B], c: &Codes, w: &[f32; B]) -> f64 {
    (0..B)
        .map(|j| {
            let e = f64::from(x[j]) - f64::from(c.d) * f64::from(c.q[j]);
            f64::from(w[j]) * e * e
        })
        .sum()
}

/// How the diagonal weight of a block element is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagWeight {
    /// Plain squared error.
    None,
    /// Mean squared activation of the input channel.
    Activation,
    /// llama.cpp's imatrix weight: activation × `sqrt(σ² + x²)`, with σ² the row's mean square.
    LlamaImatrix,
}

/// Quantizes full rows (`x.len()` multiple of `cols`) with [`q4_least_squares`].
/// `act2` is the mean squared activation per column.
pub fn q4_rows_diag(x: &[f32], cols: usize, act2: &[f32], mode: DiagWeight) -> Vec<Codes> {
    let mut out = Vec::with_capacity(x.len() / B);
    for row in x.chunks_exact(cols) {
        let sigma2 = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        for (bi, xb) in row.as_chunks::<B>().0.iter().enumerate() {
            let mut w = [1.0f32; B];
            if mode != DiagWeight::None {
                w.copy_from_slice(&act2[bi * B..bi * B + B]);
                if mode == DiagWeight::LlamaImatrix {
                    for (wj, xj) in w.iter_mut().zip(xb) {
                        *wj *= (sigma2 + xj * xj).sqrt();
                    }
                }
                // Dead channels: fall back to a tiny weight so their codes still follow x.
                let floor = w.iter().sum::<f32>() / B as f32 * 1e-4 + f32::MIN_POSITIVE;
                for wj in &mut w {
                    *wj = wj.max(floor);
                }
            }
            out.push(q4_least_squares(xb, &w));
        }
    }
    out
}

/// Coordinate descent on `tr (Ŵ H Ŵᵀ) - 2 tr (Ŵ Bᵀ)` for a slice of rows.
///
/// `h` is the damped `cols × cols` second-moment matrix of the (possibly quantized) inputs, and
/// `grad` holds `B - Ŵ H` for the initial codes (`rows × cols`); both the codes and the gradient
/// are updated in place. With `B = W H` this is the GPTQ objective. Block scales are refitted
/// inside every block visit and stay binary16-representable.
pub fn solve_rows(h: &[f32], cols: usize, codes: &mut [Codes], grad: &mut [f32], sweeps: usize) {
    let bpr = cols / B;
    let rows = grad.len() / cols;
    let mut delta = vec![0.0f32; rows * B];
    for _ in 0..sweeps {
        for bi in 0..bpr {
            let mut hb = [[0.0f32; B]; B];
            for (j, r) in hb.iter_mut().enumerate() {
                let at = (bi * B + j) * cols + bi * B;
                r.copy_from_slice(&h[at..at + B]);
            }
            for r in 0..rows {
                let mut g = [0.0f32; B];
                g.copy_from_slice(&grad[r * cols + bi * B..][..B]);
                let c = &mut codes[r * bpr + bi];
                let new = solve_block(&hb, &g, c);
                for (j, dl) in delta[r * B..][..B].iter_mut().enumerate() {
                    *dl = new.d * f32::from(new.q[j]) - c.d * f32::from(c.q[j]);
                }
                *c = new;
            }
            // grad -= delta · H[block, :], tiled so a slice of H's 32 rows stays in cache.
            const TILE: usize = 768;
            for t0 in (0..cols).step_by(TILE) {
                let t1 = (t0 + TILE).min(cols);
                for r in 0..rows {
                    let dl = &delta[r * B..][..B];
                    if dl.iter().all(|v| *v == 0.0) {
                        continue;
                    }
                    let gr = &mut grad[r * cols + t0..r * cols + t1];
                    for q in (0..B).step_by(4) {
                        let hr = |k: usize| &h[(bi * B + q + k) * cols..][t0..t1];
                        let (h0, h1, h2, h3) = (hr(0), hr(1), hr(2), hr(3));
                        let (d0, d1, d2, d3) = (dl[q], dl[q + 1], dl[q + 2], dl[q + 3]);
                        for (i, g) in gr.iter_mut().enumerate() {
                            *g -= d0 * h0[i] + d1 * h1[i] + d2 * h2[i] + d3 * h3[i];
                        }
                    }
                }
            }
        }
    }
}

/// Improves one block with the rest of its row fixed. `g` is the gradient at the current codes.
/// Never returns a block with a larger objective than `cur`.
fn solve_block(h: &[[f32; B]; B], g: &[f32; B], cur: &Codes) -> Codes {
    let mut gl = *g;
    let mut c = *cur;
    if c.d == 0.0 {
        // Empty block: restart from the scale that would fit the diagonal target.
        let t: [f32; B] = std::array::from_fn(|j| g[j] / h[j][j].max(f32::MIN_POSITIVE));
        let w: [f32; B] = std::array::from_fn(|j| h[j][j]);
        c = q4_least_squares(&t, &w);
        for j in 0..B {
            let dl = c.d * f32::from(c.q[j]);
            for (a, b) in gl.iter_mut().zip(&h[j]) {
                *a -= dl * b;
            }
        }
    }
    for pass in 0..3 {
        let mut changed = false;
        if c.d != 0.0 {
            let id = 1.0 / c.d;
            for j in 0..B {
                let hjj = h[j][j];
                if hjj <= 0.0 {
                    continue;
                }
                let old = c.q[j];
                let t = f32::from(old) + gl[j] / hjj * id;
                let q = t.round().clamp(-8.0, 7.0) as i8;
                if q != old {
                    changed = true;
                    c.q[j] = q;
                    let dl = c.d * f32::from(q - old);
                    for (a, b) in gl.iter_mut().zip(&h[j]) {
                        *a -= dl * b;
                    }
                }
            }
        }
        if pass > 0 && !changed {
            break;
        }
        // Closed-form scale for these codes.
        let mut hq = [0.0f32; B];
        for j in 0..B {
            let qj = f32::from(c.q[j]);
            if qj != 0.0 {
                for (a, b) in hq.iter_mut().zip(&h[j]) {
                    *a += qj * b;
                }
            }
        }
        let num: f32 = (0..B).map(|j| f32::from(c.q[j]) * gl[j]).sum();
        let den: f32 = (0..B).map(|j| f32::from(c.q[j]) * hq[j]).sum();
        if den > 0.0 {
            let nd = f16_to_f32(f16_nearest(c.d + num / den));
            let dd = nd - c.d;
            // Rounding to binary16 can undo a tiny gain: keep the step only if it helps.
            if dd != 0.0 && nd.is_finite() && dd * (2.0 * num - dd * den) > 0.0 {
                c.d = nd;
                for (a, b) in gl.iter_mut().zip(&hq) {
                    *a -= dd * b;
                }
            }
        }
    }
    // Objective change = -(δ·(g + gl)); guard against f32 drift.
    let gain: f32 = (0..B)
        .map(|j| (c.d * f32::from(c.q[j]) - cur.d * f32::from(cur.q[j])) * (g[j] + gl[j]))
        .sum();
    if gain > 0.0 { c } else { *cur }
}

/// `Q8_0` rows as ggml writes them (`d = max|x| / 127`, stored to nearest even).
pub fn q8_rows(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / B * 34);
    for b in x.as_chunks::<B>().0 {
        let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16_nearest(d).to_le_bytes());
        out.extend(b.iter().map(|v| (v * id).round() as i8 as u8));
    }
    out
}

/// One tensor to write; `dims` has `ne[0]` (row length) first.
pub struct OutTensor<'a> {
    pub name: &'a str,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub data: std::borrow::Cow<'a, [u8]>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn type_id(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::Str(x) => put_str(out, x),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(items) => {
            // An empty array loses its element type when parsed; write it as strings.
            out.extend_from_slice(&items.first().map_or(8, type_id).to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for i in items {
                put_value(out, i);
            }
        }
    }
}

/// Writes a GGUF file with `template`'s version, metadata and alignment and the given tensors.
/// Returns the number of bytes written.
pub fn write_gguf<W: Write>(
    w: &mut W,
    template: &GgufFile,
    tensors: &[OutTensor<'_>],
) -> Result<u64, String> {
    let a = template.alignment;
    let pad = |n: u64| n.div_ceil(a) * a - n;
    let mut head = GGUF_MAGIC.to_vec();
    head.extend_from_slice(&template.version.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(template.metadata.len() as u64).to_le_bytes());
    for (k, v) in &template.metadata {
        put_str(&mut head, k);
        head.extend_from_slice(&type_id(v).to_le_bytes());
        put_value(&mut head, v);
    }
    let mut off = 0u64;
    for t in tensors {
        let n: u64 = t.dims.iter().product();
        let (per, bytes) = t
            .ggml_type
            .block_layout()
            .ok_or_else(|| format!("{}: type cannot be written", t.name))?;
        if t.data.len() as u64 != n / per * bytes {
            return Err(format!("{}: data does not match its shape", t.name));
        }
        put_str(&mut head, t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ggml_type.id().to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
        off += t.data.len() as u64;
        off += pad(off);
    }
    head.resize(head.len() + pad(head.len() as u64) as usize, 0);
    let io = |e: std::io::Error| format!("I/O error: {:?}", e.kind());
    w.write_all(&head).map_err(io)?;
    let zeros = vec![0u8; a as usize];
    for t in tensors {
        w.write_all(&t.data).map_err(io)?;
        w.write_all(&zeros[..pad(t.data.len() as u64) as usize])
            .map_err(io)?;
    }
    w.flush().map_err(io)?;
    Ok(head.len() as u64 + off)
}

/// `Q4_0` blocks as file bytes.
pub fn q4_bytes(blocks: &[Q4Block]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * 18);
    for b in blocks {
        out.extend_from_slice(&b.d_bits.to_le_bytes());
        out.extend_from_slice(&b.qs);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufLimits, decode_q4_0};
    use std::io::Cursor;

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f(&mut self) -> f32 {
            (self.u() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
        /// Peaked, roughly weight-like values.
        fn w(&mut self) -> f32 {
            let v = self.f() + self.f() + self.f();
            v * v.abs() * 0.05
        }
    }

    #[test]
    fn f16_nearest_round_trips_every_finite_half_and_rounds_ties_to_even() {
        for h in 0..=0xFFFFu16 {
            if h & 0x7C00 != 0x7C00 {
                assert_eq!(f16_nearest(f16_to_f32(h)), h);
            }
        }
        let mid = |h: u16| (f16_to_f32(h) + f16_to_f32(h + 1)) / 2.0;
        assert_eq!(f16_nearest(mid(0x3C00)), 0x3C00);
        assert_eq!(f16_nearest(mid(0x3C01)), 0x3C02);
        assert_eq!(f16_nearest(mid(0x0001)), 0x0002);
        assert_eq!(
            f16_nearest(f32::from_bits(mid(0x3C00).to_bits() + 1)),
            0x3C01
        );
        assert_eq!(f16_nearest(1e9), 0x7C00);
        assert_eq!(f16_nearest(-1e-12), 0x8000);
    }

    #[test]
    fn codes_pack_like_the_reader_unpacks() {
        let mut rng = Rng(1);
        let q: [i8; B] = std::array::from_fn(|_| (rng.u() % 16) as i8 - 8);
        let c = Codes { q, d: -0.125 };
        let p = c.pack();
        assert_eq!(Codes::unpack(&p), c);
        let mut out = Vec::new();
        decode_q4_0(&q4_bytes(&[p]), &mut out);
        assert_eq!(out, vec![p]);
    }

    #[test]
    fn reference_block_maps_the_largest_value_to_minus_eight() {
        let mut rng = Rng(2);
        for _ in 0..200 {
            let x: [f32; B] = std::array::from_fn(|_| rng.w());
            let c = Codes::unpack(&q4_ref(&x));
            let jm = (0..B)
                .max_by(|a, b| x[*a].abs().total_cmp(&x[*b].abs()))
                .unwrap();
            assert_eq!(c.q[jm], -8);
            assert!((c.d * -8.0 - x[jm]).abs() <= x[jm].abs() * 1e-3);
        }
        assert_eq!(Codes::unpack(&q4_ref(&[0.0; B])).q, [0; B]);
    }

    #[test]
    fn least_squares_beats_the_reference_and_a_dense_scale_grid() {
        let mut rng = Rng(3);
        for case in 0..60 {
            let x: [f32; B] = std::array::from_fn(|_| rng.w());
            let w: [f32; B] = std::array::from_fn(|_| {
                if case % 2 == 0 {
                    1.0
                } else {
                    rng.f().abs() + 1e-3
                }
            });
            let e = block_error(&x, &q4_least_squares(&x, &w), &w);
            let r = block_error(&x, &Codes::unpack(&q4_ref(&x)), &w);
            assert!(e <= r * 1.0001, "{e} > {r}");
            let m = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            for i in 1..4000 {
                for s in [1.0f32, -1.0] {
                    let d = s * m * i as f32 / 4000.0;
                    let c = Codes {
                        q: round_codes(&x, d),
                        d,
                    };
                    // Slack covers rounding the stored scale to binary16.
                    assert!(e <= block_error(&x, &c, &w) * 1.002, "case {case} d {d}");
                }
            }
        }
    }

    #[test]
    fn least_squares_handles_degenerate_blocks() {
        let one = [1.0f32; B];
        assert_eq!(q4_least_squares(&[0.0; B], &one).d, 0.0);
        let mut x = [0.0f32; B];
        x[5] = 0.3;
        let c = q4_least_squares(&x, &one);
        assert!(block_error(&x, &c, &one) < 1e-7);
        assert_eq!(q4_least_squares(&x, &[0.0; B]).d, 0.0);
    }

    fn objective(h: &[f32], cols: usize, w: &[f32], codes: &[Codes]) -> f64 {
        let e: Vec<f64> = (0..cols)
            .map(|j| {
                let c = &codes[j / B];
                f64::from(w[j]) - f64::from(c.d) * f64::from(c.q[j % B])
            })
            .collect();
        let mut s = 0.0;
        for i in 0..cols {
            for j in 0..cols {
                s += e[i] * f64::from(h[i * cols + j]) * e[j];
            }
        }
        s
    }

    #[test]
    fn coordinate_descent_lowers_the_true_quadratic_error_every_sweep() {
        let mut rng = Rng(4);
        let cols = 96;
        // Correlated inputs: low-rank signal plus noise.
        let basis: Vec<f32> = (0..6 * cols).map(|_| rng.f()).collect();
        let mut h = vec![0.0f32; cols * cols];
        for _ in 0..400 {
            let z: Vec<f32> = (0..6).map(|_| rng.f() * 2.0).collect();
            let a: Vec<f32> = (0..cols)
                .map(|j| (0..6).map(|k| z[k] * basis[k * cols + j]).sum::<f32>() + rng.f() * 0.3)
                .collect();
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += a[i] * a[j] / 400.0;
                }
            }
        }
        let act2: Vec<f32> = (0..cols).map(|j| h[j * cols + j]).collect();
        let (mut first, mut last) = (0.0, 0.0);
        for _ in 0..12 {
            let w: Vec<f32> = (0..cols).map(|_| rng.w()).collect();
            let mut codes = q4_rows_diag(&w, cols, &act2, DiagWeight::Activation);
            let mut prev = objective(&h, cols, &w, &codes);
            first += prev;
            let mut grad: Vec<f32> = (0..cols)
                .map(|j| {
                    (0..cols)
                        .map(|i| {
                            let c = &codes[i / B];
                            (w[i] - c.d * f32::from(c.q[i % B])) * h[i * cols + j]
                        })
                        .sum()
                })
                .collect();
            for _ in 0..4 {
                solve_rows(&h, cols, &mut codes, &mut grad, 1);
                let now = objective(&h, cols, &w, &codes);
                assert!(now <= prev * 1.0001, "{now} > {prev}");
                prev = now;
            }
            for c in &codes {
                assert_eq!(f16_to_f32(f16_nearest(c.d)), c.d);
                assert!(c.q.iter().all(|q| (-8..=7).contains(q)));
            }
            last += prev;
        }
        assert!(last < 0.6 * first, "{last} vs {first}");
    }

    #[test]
    fn gguf_writer_round_trips_through_the_reader() {
        let t = GgufFile {
            version: 3,
            metadata: vec![
                (
                    "general.architecture".into(),
                    GgufValue::Str("qwen2".into()),
                ),
                ("x.u32".into(), GgufValue::U32(7)),
                ("x.f32".into(), GgufValue::F32(0.5)),
                ("x.b".into(), GgufValue::Bool(true)),
                (
                    "x.arr".into(),
                    GgufValue::Array(vec![GgufValue::I32(-1), GgufValue::I32(2)]),
                ),
            ],
            tensors: Vec::new(),
            alignment: 32,
            data_offset: 0,
            file_len: 0,
        };
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.01).collect();
        let blocks: Vec<Q4Block> = x.as_chunks::<B>().0.iter().map(q4_ref).collect();
        let tensors = vec![
            OutTensor {
                name: "a",
                dims: vec![32, 2],
                ggml_type: GgmlType::Q4_0,
                data: q4_bytes(&blocks).into(),
            },
            OutTensor {
                name: "b",
                dims: vec![64],
                ggml_type: GgmlType::Q8_0,
                data: q8_rows(&x).into(),
            },
        ];
        let mut buf = Vec::new();
        let n = write_gguf(&mut buf, &t, &tensors).unwrap();
        assert_eq!(n, buf.len() as u64);
        let lim = GgufLimits::default();
        let mut r = Cursor::new(&buf);
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        assert_eq!(g.metadata, t.metadata);
        let a = g.tensor("a").unwrap();
        assert_eq!(g.read_q4_0_blocks(&mut r, a, &lim).unwrap(), blocks);
        let b = g
            .read_tensor_bytes(&mut r, g.tensor("b").unwrap(), &lim)
            .unwrap();
        assert_eq!(b, q8_rows(&x));
        let mut wrong = tensors;
        wrong[0].dims = vec![64, 2];
        assert!(write_gguf(&mut Vec::new(), &t, &wrong).is_err());
    }
}
