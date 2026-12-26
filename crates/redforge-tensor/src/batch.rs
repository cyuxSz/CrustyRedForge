//! Batched Qwen2 evaluator in `f32`, layer by layer over many token sequences at once.
//!
//! [`crate::qwen2`] runs one token at a time through the integer kernels; this module trades that
//! for throughput so a quantizer can be calibrated and judged on thousands of positions. Inputs of
//! quantized matrices go through the same `Q8_0` rounding as the kernels
//! ([`crate::gguf::quantize_row_q8_0`]) and are then multiplied in `f32`, which matches the
//! integer path up to float summation order.

use crate::f16_to_f32;
use crate::gguf::quantize_row_q8_0;
use crate::qwen2::Qwen2Config;

/// Output rows computed together by the matmul kernel.
const NR: usize = 16;
/// Input rows computed together by the matmul kernel.
const MR: usize = 6;

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

pub fn threads() -> usize {
    std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1)
        .min(64)
}

/// `rows × cols` weights stored as panels of [`NR`] rows, column by column.
pub struct Packed {
    pub rows: usize,
    pub cols: usize,
    panels: Vec<[f32; NR]>,
}

impl Packed {
    pub fn new(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let mut panels = vec![[0.0f32; NR]; rows.div_ceil(NR) * cols];
        for (r, row) in w.chunks_exact(cols).enumerate() {
            let p = &mut panels[r / NR * cols..][..cols];
            for (dst, v) in p.iter_mut().zip(row) {
                dst[r % NR] = *v;
            }
        }
        Self { rows, cols, panels }
    }
}

#[inline(always)]
fn kernel<const K: usize>(x: &[f32], cols: usize, panel: &[[f32; NR]]) -> [[f32; NR]; K] {
    let mut acc = [[0.0f32; NR]; K];
    let xs: [&[f32]; K] = std::array::from_fn(|k| &x[k * cols..][..cols]);
    for (c, p) in panel[..cols].iter().enumerate() {
        for k in 0..K {
            let v = xs[k][c];
            for i in 0..NR {
                acc[k][i] = fma(v, p[i], acc[k][i]);
            }
        }
    }
    acc
}

fn matmul_serial(x: &[f32], w: &Packed, out: &mut [f32]) {
    let (cols, rows) = (w.cols, w.rows);
    for (pi, panel) in w.panels.chunks_exact(cols).enumerate() {
        let r0 = pi * NR;
        let nr = NR.min(rows - r0);
        let mut t = 0;
        let n = x.len() / cols;
        while t < n {
            if n - t >= MR {
                let a = kernel::<MR>(&x[t * cols..], cols, panel);
                for (k, row) in a.iter().enumerate() {
                    out[(t + k) * rows + r0..][..nr].copy_from_slice(&row[..nr]);
                }
                t += MR;
            } else {
                let a = kernel::<1>(&x[t * cols..], cols, panel);
                out[t * rows + r0..][..nr].copy_from_slice(&a[0][..nr]);
                t += 1;
            }
        }
    }
}

/// `out[t] = W · x[t]` for every row `t` of `x`, split over threads by `t`.
pub fn matmul(x: &[f32], w: &Packed, out: &mut [f32]) {
    let n = x.len() / w.cols;
    assert_eq!(out.len(), n * w.rows);
    let chunk = n.div_ceil(threads()).div_ceil(MR) * MR;
    if n <= MR {
        return matmul_serial(x, w, out);
    }
    std::thread::scope(|s| {
        for (xc, oc) in x.chunks(chunk * w.cols).zip(out.chunks_mut(chunk * w.rows)) {
            s.spawn(move || matmul_serial(xc, w, oc));
        }
    });
}

/// `h += aᵀ · b` for row-major `a`, `b` (`t × cols`). When both are the same data only the lower
/// panels are computed; call [`mirror`] once at the end.
pub fn gram(a: &[f32], b: &[f32], cols: usize, h: &mut [f32], symmetric: bool) {
    let t = a.len() / cols;
    let transpose = |m: &[f32]| {
        let mut o = vec![0.0f32; m.len()];
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, v) in row.iter().enumerate() {
                o[j * t + i] = *v;
            }
        }
        o
    };
    let at = transpose(a);
    let bp = Packed::new(&transpose(b), cols, t);
    let nt = threads();
    let mut parts: Vec<Vec<(usize, &mut [f32])>> = (0..nt).map(|_| Vec::new()).collect();
    for (i, c) in h.chunks_mut(MR * cols).enumerate() {
        parts[i % nt].push((i * MR, c));
    }
    std::thread::scope(|s| {
        for part in parts {
            let (at, bp) = (&at, &bp);
            s.spawn(move || {
                let mut part = part;
                // Panels outside, row groups inside: the larger operand stays in L2.
                for (pi, panel) in bp.panels.chunks_exact(t).enumerate() {
                    let c0 = pi * NR;
                    let nc = NR.min(cols - c0);
                    for (r0, hc) in &mut part {
                        let (r0, nrow) = (*r0, hc.len() / cols);
                        if symmetric && c0 >= r0 + nrow {
                            continue;
                        }
                        let mut put = |k: usize, row: &[f32; NR]| {
                            for (d, v) in hc[k * cols + c0..][..nc].iter_mut().zip(row) {
                                *d += v;
                            }
                        };
                        if nrow == MR {
                            let a = kernel::<MR>(&at[r0 * t..], t, panel);
                            for (k, row) in a.iter().enumerate() {
                                put(k, row);
                            }
                        } else {
                            for k in 0..nrow {
                                put(k, &kernel::<1>(&at[(r0 + k) * t..], t, panel)[0]);
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Copies the lower triangle over the upper one.
pub fn mirror(h: &mut [f32], n: usize) {
    for i in 0..n {
        for j in i + 1..n {
            h[i * n + j] = h[j * n + i];
        }
    }
}

/// `x` rounded to `Q8_0` and back, row by row, exactly as the kernels see it.
pub fn fake_q8(x: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let chunk = (x.len() / cols).div_ceil(threads()).max(1) * cols;
    std::thread::scope(|s| {
        for (xc, oc) in x.chunks(chunk).zip(out.chunks_mut(chunk)) {
            s.spawn(move || {
                for (xr, or) in xc.chunks(cols).zip(oc.chunks_mut(cols)) {
                    for (b, o) in quantize_row_q8_0(xr).iter().zip(or.chunks_mut(32)) {
                        let d = f16_to_f32(b.d_bits);
                        for (ov, q) in o.iter_mut().zip(&b.qs) {
                            *ov = f32::from(*q) * d;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Matrix sites of a layer, in evaluation order.
pub const SITES: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// `(rows, cols)` of a site.
pub fn site_shape(c: &Qwen2Config, site: usize) -> (usize, usize) {
    let kv = c.n_kv_head * c.head_dim;
    match site {
        0 | 3 => (c.dim, c.dim),
        1 | 2 => (kv, c.dim),
        4 | 5 => (c.ffn_dim, c.dim),
        _ => (c.dim, c.ffn_dim),
    }
}

/// Unquantized vectors of a layer.
#[derive(Clone)]
pub struct LayerVecs {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// Biases of q, k and v.
    pub bias: [Vec<f32>; 3],
}

/// One matrix ready to multiply; `q8` says whether its input is rounded to `Q8_0` first.
pub struct Weight {
    pub w: Packed,
    pub q8: bool,
}

/// `y = W · x` with the site's activation rounding. `x8` is `fake_q8(x)` when already known.
pub fn apply(w: &Weight, x: &[f32], x8: &[f32]) -> Vec<f32> {
    let x = if w.q8 { x8 } else { x };
    let mut out = vec![0.0f32; x.len() / w.w.cols * w.w.rows];
    matmul(x, &w.w, &mut out);
    out
}

pub fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (xr, or) in x.chunks(w.len()).zip(out.chunks_mut(w.len())) {
        let ms = xr
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / w.len() as f64;
        let inv = (1.0 / (ms + f64::from(eps)).sqrt()) as f32;
        for ((o, v), g) in or.iter_mut().zip(xr).zip(w) {
            *o = v * inv * g;
        }
    }
    out
}

/// Attention from raw `q`, `k`, `v` (before biases) to the input of `attn_output`.
/// Sequences of `seq` tokens are independent.
pub fn attention(
    c: &Qwen2Config,
    lv: &LayerVecs,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    seq: usize,
) -> Vec<f32> {
    let kv = c.n_kv_head * c.head_dim;
    let hd = c.head_dim;
    let half = hd / 2;
    let group = c.n_head / c.n_kv_head;
    let table: Vec<(f32, f32)> = (0..seq)
        .flat_map(|pos| {
            (0..half).map(move |i| {
                let f = f64::from(c.rope_base).powf(-2.0 * i as f64 / hd as f64);
                let (s, c) = (pos as f64 * f).sin_cos();
                (s as f32, c as f32)
            })
        })
        .collect();
    let prepare = |m: &mut [f32], width: usize, bias: &[f32], rope: bool| {
        for (t, row) in m.chunks_mut(width).enumerate() {
            for (a, b) in row.iter_mut().zip(bias) {
                *a += b;
            }
            if rope {
                let tb = &table[t * half..][..half];
                for h in row.chunks_mut(hd) {
                    let (lo, hi) = h.split_at_mut(half);
                    for ((a, b), (s, c)) in lo.iter_mut().zip(hi).zip(tb) {
                        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
                    }
                }
            }
        }
    };
    let mut out = vec![0.0f32; q.len()];
    let nseq = q.len() / c.dim / seq;
    let per = nseq.div_ceil(threads()).max(1) * seq;
    std::thread::scope(|s| {
        for (((q, k), v), o) in q
            .chunks_mut(per * c.dim)
            .zip(k.chunks_mut(per * kv))
            .zip(v.chunks_mut(per * kv))
            .zip(out.chunks_mut(per * c.dim))
        {
            let prepare = &prepare;
            s.spawn(move || {
                let mut scores = vec![0.0f32; seq];
                for (((q, k), v), o) in q
                    .chunks_mut(seq * c.dim)
                    .zip(k.chunks_mut(seq * kv))
                    .zip(v.chunks_mut(seq * kv))
                    .zip(o.chunks_mut(seq * c.dim))
                {
                    prepare(q, c.dim, &lv.bias[0], true);
                    prepare(k, kv, &lv.bias[1], true);
                    prepare(v, kv, &lv.bias[2], false);
                    let scale = 1.0 / (hd as f32).sqrt();
                    for t in 0..seq {
                        for h in 0..c.n_head {
                            let at = h / group * hd;
                            let qh = &q[t * c.dim + h * hd..][..hd];
                            let mut max = f32::NEG_INFINITY;
                            for (u, sc) in scores[..=t].iter_mut().enumerate() {
                                *sc = dot(qh, &k[u * kv + at..][..hd]) * scale;
                                max = max.max(*sc);
                            }
                            let mut sum = 0.0;
                            for sc in &mut scores[..=t] {
                                *sc = (*sc - max).exp();
                                sum += *sc;
                            }
                            let oh = &mut o[t * c.dim + h * hd..][..hd];
                            for (u, sc) in scores[..=t].iter().enumerate() {
                                let p = sc / sum;
                                for (a, b) in oh.iter_mut().zip(&v[u * kv + at..][..hd]) {
                                    *a = fma(p, *b, *a);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ca, cb) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0);
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..16 {
            acc[i] = fma(x[i], y[i], acc[i]);
        }
    }
    let tail = ca.len() * 16;
    acc.iter().sum::<f32>()
        + a[tail..]
            .iter()
            .zip(&b[tail..])
            .map(|(x, y)| x * y)
            .sum::<f32>()
}

/// SwiGLU product `silu(gate) · up`, written into `gate`.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    let chunk = gate.len().div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (g, u) in gate.chunks_mut(chunk).zip(up.chunks(chunk)) {
            s.spawn(move || {
                for (g, u) in g.iter_mut().zip(u) {
                    *g = *g / (1.0 + (-*g).exp()) * u;
                }
            });
        }
    });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Runs a whole layer on `x` (`n × dim`) in place, `batch` tokens at a time.
pub fn run_layer(
    c: &Qwen2Config,
    lv: &LayerVecs,
    w: &[Weight; 7],
    x: &mut [f32],
    seq: usize,
    batch: usize,
) {
    let q8 = |x: &[f32], cols, ws: &[&Weight]| {
        if ws.iter().any(|w| w.q8) {
            fake_q8(x, cols)
        } else {
            Vec::new()
        }
    };
    for x in x.chunks_mut(batch * c.dim) {
        let h = rmsnorm_rows(x, &lv.attn_norm, c.rms_eps);
        let h8 = q8(&h, c.dim, &[&w[0], &w[1], &w[2]]);
        let mut q = apply(&w[0], &h, &h8);
        let mut k = apply(&w[1], &h, &h8);
        let mut v = apply(&w[2], &h, &h8);
        let a = attention(c, lv, &mut q, &mut k, &mut v, seq);
        let a8 = q8(&a, c.dim, &[&w[3]]);
        add(x, &apply(&w[3], &a, &a8));
        let h = rmsnorm_rows(x, &lv.ffn_norm, c.rms_eps);
        let h8 = q8(&h, c.dim, &[&w[4], &w[5]]);
        let mut g = apply(&w[4], &h, &h8);
        swiglu(&mut g, &apply(&w[5], &h, &h8));
        let g8 = q8(&g, c.ffn_dim, &[&w[6]]);
        add(x, &apply(&w[6], &g, &g8));
    }
}

/// Per-position comparison of a candidate against the original model.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Score {
    pub nll_ref: f64,
    pub nll: f64,
    /// `KL(original ‖ candidate)` over the whole vocabulary, in nats.
    pub kl: f64,
    pub same_top1: f64,
    pub n: f64,
}

/// Scores logits of `n` positions against the reference logits and the true next tokens.
pub fn score(reference: &[f32], cand: &[f32], next: &[usize], vocab: usize) -> Score {
    let part = next.len().div_ceil(threads()).max(1);
    let one = |r: &[f32], c: &[f32], t: usize| {
        let stat = |l: &[f32]| {
            let (mut m, mut am) = (f32::NEG_INFINITY, 0);
            for (i, v) in l.iter().enumerate() {
                if *v > m {
                    (m, am) = (*v, i);
                }
            }
            let mut s = 0.0f64;
            for ch in l.chunks(1024) {
                s += f64::from(ch.iter().map(|v| (v - m).exp()).sum::<f32>());
            }
            (am, f64::from(m) + s.ln())
        };
        let ((ar, zr), (ac, zc)) = (stat(r), stat(c));
        // KL = Σ p (r - c) - zr + zc
        let mut e = 0.0f64;
        let zrf = zr as f32;
        for (rc, cc) in r.chunks(1024).zip(c.chunks(1024)) {
            e += f64::from(
                rc.iter()
                    .zip(cc)
                    .map(|(a, b)| (a - zrf).exp() * (a - b))
                    .sum::<f32>(),
            );
        }
        Score {
            nll_ref: zr - f64::from(r[t]),
            nll: zc - f64::from(c[t]),
            kl: e - zr + zc,
            same_top1: f64::from(u8::from(ar == ac)),
            n: 1.0,
        }
    };
    let add = |a: Score, b: Score| Score {
        nll_ref: a.nll_ref + b.nll_ref,
        nll: a.nll + b.nll,
        kl: a.kl + b.kl,
        same_top1: a.same_top1 + b.same_top1,
        n: a.n + b.n,
    };
    std::thread::scope(|s| {
        let hs: Vec<_> = next
            .chunks(part)
            .zip(reference.chunks(part * vocab))
            .zip(cand.chunks(part * vocab))
            .map(|((t, r), c)| {
                s.spawn(move || {
                    t.iter()
                        .zip(r.chunks(vocab).zip(c.chunks(vocab)))
                        .map(|(t, (r, c))| one(r, c, *t))
                        .fold(Score::default(), add)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap_or_default())
            .fold(Score::default(), add)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn matmul_and_gram_match_the_naive_loops() {
        for (n, rows, cols) in [(1, 5, 32), (13, 33, 64), (40, 16, 96)] {
            let (x, w) = (noise(n * cols, 1), noise(rows * cols, 2));
            let mut out = vec![0.0; n * rows];
            matmul(&x, &Packed::new(&w, rows, cols), &mut out);
            for t in 0..n {
                for r in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|c| f64::from(x[t * cols + c]) * f64::from(w[r * cols + c]))
                        .sum();
                    assert!((f64::from(out[t * rows + r]) - want).abs() < 1e-4);
                }
            }
            let y = noise(n * cols, 3);
            for sym in [true, false] {
                let b = if sym { &x } else { &y };
                let mut h = vec![0.0; cols * cols];
                gram(&x, b, cols, &mut h, sym);
                if sym {
                    mirror(&mut h, cols);
                }
                for i in 0..cols {
                    for j in 0..cols {
                        let want: f32 = (0..n).map(|t| x[t * cols + i] * b[t * cols + j]).sum();
                        assert!((h[i * cols + j] - want).abs() < 1e-3, "{sym} {i} {j}");
                    }
                }
            }
        }
    }

    #[test]
    fn score_of_identical_logits_is_zero_kl_and_full_agreement() {
        let l = noise(3 * 2000, 5)
            .iter()
            .map(|v| v * 8.0)
            .collect::<Vec<_>>();
        let s = score(&l, &l, &[1, 2, 3], 2000);
        assert!(s.kl.abs() < 1e-5 && s.same_top1 == 3.0 && s.n == 3.0);
        assert_eq!(s.nll, s.nll_ref);
        let other = noise(3 * 2000, 6);
        assert!(score(&l, &other, &[1, 2, 3], 2000).kl > 0.0);
    }
}
