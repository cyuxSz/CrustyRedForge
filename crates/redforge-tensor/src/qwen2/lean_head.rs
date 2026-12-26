//! An LM head that is not in RAM and still picks the same token.
//!
//! **Bottleneck.** In Qwen2.5-0.5B `Q4_0`, `output.weight` (`Q8_0`) is 138 MiB: a third of the
//! resident weights and 40% of the bytes read per token, to find one maximum. The same file holds
//! a second, coarser copy of (nearly) the same matrix: `token_embd.weight` in `Q4_0`, because the
//! model ties both tables and the converter quantized them separately.
//!
//! **Idea.** Use the embedding table that is already in RAM as a sketch of the head. For row `i`,
//! `w_i = s_i + r_i` with `s_i` the `Q4_0` row and `r_i` the residual, so
//! `w_i·x = s_i·x + r_i·x`. The residual is split once, offline, along `k` fixed directions `v_j`:
//! `r_i = Σ p_ij v_j + t_i`, with `p_ij` rounded to `i8` *before* `t_i` is taken, so nothing is
//! lost. With `x = Σ c_j v_j + y` (`c = Vx`),
//!
//! `w_i·x = s_i·x + Σ p_ij c_j + t_i·y + (V t_i)·c ≤ s_i·x + Σ p_ij c_j + ‖t_i‖‖y‖ + δ‖c‖`,
//!
//! `δ = max_i ‖V t_i‖`. This holds for **any** `v_j` (not even orthogonal), so the directions only
//! change how many rows survive, never the answer, and a file of directions needs no trust.
//! Rows whose bound is below the best exact logit cannot win. The others are read from the GGUF
//! file, one row at a time, and scored with the same integer kernel as the head in RAM.
//!
//! **Exactness.** "Exact" is against [`Path::Optimized`] with the head in RAM: same `f32` logit
//! for every returned token, same argmax with the same tie rule (lowest index). The bound carries
//! a slack for the `f32` rounding of both dot products. If the input or a bound is not finite, or
//! too many rows survive, the whole head is streamed from the file: slower, still exact.
//! For sampling: top-k and min-p get exactly the tokens they keep, with their exact logits.
//! Full softmax, top-p alone and perplexity need every logit, so they need the full scan.
//!
//! Models without a twin (one `Q8_0` table for both uses) get a `Q4_0` sketch built at load.

use super::{Matrix, Path};
use crate::gguf::{GgmlType, GgufFile, Q8_0_BLOCK_BYTES, quantize_row_q8_0};
use crate::packed;
use crate::rows8::CpuRows8Backend;
use crate::{ComputeBackend, Q4Block, Q8Block, f16_to_f32, f32_to_f16, q8_0_row_dot};
use std::borrow::Cow;

const RB: usize = Q8_0_BLOCK_BYTES as usize;

/// Positioned reads of the `Q8_0` head, shared by all threads.
pub trait RowSource: Sync {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()>;
}

/// The head inside a GGUF file on disk.
pub struct FileRows {
    #[cfg(any(unix, windows))]
    file: std::fs::File,
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<std::fs::File>,
    base: u64,
}

impl FileRows {
    /// `output.weight`, or `token_embd.weight` when the head is tied. Returns its `(rows, cols)`.
    pub fn open(g: &GgufFile, file: std::fs::File) -> Result<(Self, usize, usize), String> {
        let t = g
            .tensor("output.weight")
            .or_else(|| g.tensor("token_embd.weight"))
            .ok_or("the file has no LM head")?;
        if t.ggml_type != GgmlType::Q8_0 || t.dims.len() != 2 {
            return Err(format!("{}: a Q8_0 matrix is needed", t.name));
        }
        let dim = |i: usize| usize::try_from(t.dims[i]).map_err(|e| e.to_string());
        let (cols, rows) = (dim(0)?, dim(1)?);
        let base = g
            .data_offset
            .checked_add(t.offset)
            .ok_or("tensor offset overflows")?;
        #[cfg(not(any(unix, windows)))]
        let file = std::sync::Mutex::new(file);
        Ok((Self { file, base }, rows, cols))
    }
}

impl RowSource for FileRows {
    #[cfg(unix)]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, buf, self.base + offset)
    }

    #[cfg(windows)]
    fn read_at(&self, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
        let mut at = self.base + offset;
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(&self.file, buf, at) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    at += n as u64;
                    buf = &mut buf[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = self
            .file
            .lock()
            .map_err(|_| std::io::Error::other("poisoned lock"))?;
        f.seek(SeekFrom::Start(self.base + offset))?;
        f.read_exact(buf)
    }
}

/// The head as bytes in memory (tests, or a machine with RAM to spare).
impl RowSource for Vec<u8> {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        let src = usize::try_from(offset)
            .ok()
            .and_then(|o| self.get(o..o.checked_add(buf.len())?))
            .ok_or(std::io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(src);
        Ok(())
    }
}

/// Which tokens the caller needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Keep {
    /// The maximum (and its ties).
    Greedy,
    /// The `k` best (and ties with the k-th).
    TopK(usize),
    /// `p ≥ min_p · p_max` at `temperature`.
    MinP { min_p: f32, temperature: f32 },
}

/// Work done by one call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeadStats {
    /// Head rows read from the source.
    pub rows_read: usize,
    /// The bound was useless and the whole head was streamed.
    pub full_scan: bool,
}

pub struct LeanHead<'a, S> {
    source: S,
    rows: usize,
    cols: usize,
    sketch: Cow<'a, [Q4Block]>,
    /// The sketch went through [`packed::pack`].
    packed: bool,
    dirs: Vec<Vec<f32>>,
    /// `rows × k` residual projections, in units of `unit[i]`.
    proj: Vec<i8>,
    unit: Vec<f32>,
    /// `‖t_i‖`, rounded up.
    rest: Vec<f32>,
    delta: f64,
    /// Upper bound of `‖w_i‖ + ‖s_i‖`, for the rounding slack.
    norm: f64,
    kernel: &'a dyn ComputeBackend,
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(16)
}

/// Splits `out` into one run of rows per core and calls `f(first_row, run)` on each.
fn par_runs(out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let chunk = out.len().div_ceil(threads()).next_multiple_of(packed::ROWS);
    if out.len() < 512 || chunk >= out.len() {
        f(0, out);
        return;
    }
    std::thread::scope(|s| {
        for (i, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || f(i * chunk, part));
        }
    });
}

fn up(v: f64) -> f32 {
    ((v * (1.0 + 1e-6)) as f32).next_up()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// ggml's `Q4_0` rounding of one `Q8_0` block, for models without a twin table.
fn sketch_block(b: &[u8]) -> Q4Block {
    let d8 = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let q = |j: usize| f32::from(b[2 + j] as i8) * d8;
    let mut max = 0f32;
    for j in 0..32 {
        if q(j).abs() > max.abs() {
            max = q(j);
        }
    }
    let d_bits = f32_to_f16(max / -8.0);
    let d = f16_to_f32(d_bits);
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let n = |j: usize| (q(j) * id + 8.5).clamp(0.0, 15.0) as u8;
    Q4Block {
        d_bits,
        qs: std::array::from_fn(|j| n(j) | (n(j + 16) << 4)),
    }
}

/// The `k` rows with the largest bounds (all of them if there are fewer).
fn top_rows(ub: &[f32], k: usize) -> Vec<u32> {
    let mut top: Vec<u32> = Vec::with_capacity(k + 1);
    let mut floor = f32::NEG_INFINITY;
    if k > 64 {
        let mut all: Vec<u32> = (0u32..).take(ub.len()).collect();
        let k = k.min(all.len());
        if k < all.len() {
            all.select_nth_unstable_by(k, |a, b| ub[*b as usize].total_cmp(&ub[*a as usize]));
        }
        all.truncate(k);
        return all;
    }
    for (r, u) in (0u32..).zip(ub) {
        if top.len() < k || *u > floor {
            let at = top.partition_point(|t| ub[*t as usize] >= *u);
            top.insert(at, r);
            top.truncate(k);
            floor = top.last().map_or(floor, |t| ub[*t as usize]);
        }
    }
    top
}

struct RowInfo {
    proj: Vec<i8>,
    unit: f32,
    rest: f32,
    delta: f64,
    norm: f64,
}

fn describe_row(raw: &[u8], sketch: &[Q4Block], dirs: &[Vec<f32>]) -> Result<RowInfo, String> {
    let mut t = Vec::with_capacity(sketch.len() * 32);
    let (mut w2, mut s2) = (0f64, 0f64);
    for (b, s) in raw.as_chunks::<RB>().0.iter().zip(sketch) {
        let d8 = f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let d4 = f64::from(f16_to_f32(s.d_bits));
        if !d8.is_finite() || !d4.is_finite() {
            return Err("a weight scale is not finite".into());
        }
        for j in 0..32 {
            let nib = if j < 16 {
                s.qs[j] & 15
            } else {
                s.qs[j - 16] >> 4
            };
            let (w, s) = (f64::from(b[2 + j] as i8) * d8, (f64::from(nib) - 8.0) * d4);
            w2 += w * w;
            s2 += s * s;
            t.push(w - s);
        }
    }
    let dot = |t: &[f64], v: &[f32]| t.iter().zip(v).map(|(a, b)| a * f64::from(*b)).sum::<f64>();
    let p: Vec<f64> = dirs.iter().map(|v| dot(&t, v)).collect();
    let top = p.iter().fold(0f64, |m, a| m.max(a.abs()));
    let unit = (top / 127.0) as f32;
    let proj: Vec<i8> = p
        .iter()
        .map(|a| {
            if unit > 0.0 {
                (a / f64::from(unit)).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            }
        })
        .collect();
    for (q, v) in proj.iter().zip(dirs) {
        let a = f64::from(*q) * f64::from(unit);
        for (x, e) in t.iter_mut().zip(v) {
            *x -= a * f64::from(*e);
        }
    }
    let left: Vec<f64> = dirs.iter().map(|v| dot(&t, v)).collect();
    Ok(RowInfo {
        proj,
        unit,
        rest: up(norm(&t)),
        delta: norm(&left),
        norm: w2.sqrt() + s2.sqrt(),
    })
}

impl<'a, S: RowSource> LeanHead<'a, S> {
    /// Uses another kernel for the bounds and the full scans. All of them give the same bits, so the
    /// tokens can't change.
    pub fn with_kernel(mut self, kernel: &'a dyn ComputeBackend) -> Self {
        self.kernel = kernel;
        self
    }

    /// Reads the head once, in small chunks, and keeps `k + 8` bytes per row (`k = dirs.len()`).
    /// `embd` is used as the sketch when it is in RAM and `Q4_0` of the same shape; otherwise a `Q4_0`
    /// sketch is built from the head.
    pub fn build(
        source: S,
        rows: usize,
        cols: usize,
        embd: impl Into<Option<&'a Matrix>>,
        dirs: Vec<Vec<f32>>,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(format!("bad head shape {rows}x{cols}"));
        }
        if dirs
            .iter()
            .any(|v| v.len() != cols || v.iter().any(|x| !x.is_finite()))
        {
            return Err("directions must be finite and as long as a row".into());
        }
        // Unit length keeps every intermediate below `‖r‖‖x‖`, so the f64 rounding of the
        // decomposition is far below the f32 slack in `bounds`.
        let dirs: Vec<Vec<f32>> = dirs
            .into_iter()
            .filter_map(|v| {
                let n = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                (n > 0.0).then(|| v.iter().map(|x| (f64::from(*x) / n) as f32).collect())
            })
            .take(256)
            .collect();
        let bpr = cols / 32;
        let twin = match embd.into() {
            Some(Matrix::Q4_0 {
                rows: r,
                cols: c,
                blocks,
            }) if (*r, *c) == (rows, cols) => Some((blocks.as_slice(), false)),
            Some(Matrix::Q4_0Packed {
                rows: r,
                cols: c,
                blocks,
            }) if (*r, *c) == (rows, cols) => Some((blocks.as_slice(), true)),
            _ => None,
        };
        const CHUNK: usize = 256;
        let next = std::sync::atomic::AtomicUsize::new(0);
        type Part = (usize, Vec<Q4Block>, Vec<RowInfo>);
        let work = || -> Result<Vec<Part>, String> {
            let mut out = Vec::new();
            let mut buf = vec![0u8; CHUNK * bpr * RB];
            loop {
                let first = CHUNK * next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if first >= rows {
                    return Ok(out);
                }
                let n = CHUNK.min(rows - first);
                let buf = &mut buf[..n * bpr * RB];
                source
                    .read_at((first * bpr * RB) as u64, buf)
                    .map_err(|e| e.to_string())?;
                let unpacked;
                let own: Vec<Q4Block> = match twin {
                    Some(_) => Vec::new(),
                    None => buf
                        .as_chunks::<RB>()
                        .0
                        .iter()
                        .map(|b| sketch_block(b))
                        .collect(),
                };
                let sk = match twin {
                    None => &own[..],
                    Some((t, false)) => &t[first * bpr..(first + n) * bpr],
                    Some((t, true)) => {
                        unpacked = packed::unpacked(t, bpr, first, n);
                        &unpacked[..]
                    }
                };
                let info = buf
                    .chunks(bpr * RB)
                    .zip(sk.chunks(bpr))
                    .map(|(raw, s)| describe_row(raw, s, &dirs))
                    .collect::<Result<Vec<_>, _>>()?;
                out.push((first, own, info));
            }
        };
        let mut parts: Vec<Part> = Vec::new();
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads()).map(|_| s.spawn(work)).collect();
            for h in hs {
                parts.extend(h.join().map_err(|_| "a worker panicked".to_string())??);
            }
            Ok::<(), String>(())
        })?;
        parts.sort_by_key(|p| p.0);
        let mut head = Self {
            source,
            kernel: &CpuRows8Backend,
            rows,
            cols,
            sketch: Cow::Borrowed(twin.map_or(&[], |t| t.0)),
            packed: twin.is_some_and(|t| t.1),
            proj: Vec::with_capacity(rows * dirs.len()),
            unit: Vec::with_capacity(rows),
            rest: Vec::with_capacity(rows),
            dirs,
            delta: 0.0,
            norm: 0.0,
        };
        let mut own = Vec::new();
        for (_, q, info) in parts {
            own.extend(q);
            for i in info {
                head.proj.extend(i.proj);
                head.unit.push(i.unit);
                head.rest.push(i.rest);
                head.delta = head.delta.max(i.delta);
                head.norm = head.norm.max(i.norm);
            }
        }
        if twin.is_none() {
            head.sketch = Cow::Owned(own);
        }
        Ok(head)
    }

    /// Bytes this head adds to RAM on top of a borrowed embedding table.
    pub fn resident_bytes(&self) -> usize {
        let own = match &self.sketch {
            Cow::Borrowed(_) => 0,
            Cow::Owned(v) => std::mem::size_of_val(&v[..]),
        };
        own + self.proj.len()
            + 4 * (self.unit.len() + self.rest.len())
            + 4 * self.cols * self.dirs.len()
    }

    /// Upper bound of every logit; `None` when the input is not finite.
    fn bounds(&self, xq: &[Q8Block]) -> Option<Vec<f32>> {
        let mut y: Vec<f64> = Vec::with_capacity(self.cols);
        for b in xq {
            let d = f64::from(f16_to_f32(b.d_bits));
            y.extend(b.qs.iter().map(|q| f64::from(*q) * d));
        }
        let xn = norm(&y);
        let c: Vec<f64> = self
            .dirs
            .iter()
            .map(|v| v.iter().zip(&y).map(|(a, b)| f64::from(*a) * b).sum())
            .collect();
        for (cj, v) in c.iter().zip(&self.dirs) {
            for (a, e) in y.iter_mut().zip(v) {
                *a -= cj * f64::from(*e);
            }
        }
        // Rounding of the two f32 dot products (sketch and exact): each sums `cols / 32` blocks
        // with three roundings per term, and `Σ_b |w_b·x_b| ≤ ‖w‖‖x‖`.
        let eps = (self.cols / 32 + 8) as f64 * f64::from(f32::EPSILON);
        let fixed = (self.delta * norm(&c) + eps * self.norm * xn) * (1.0 + 1e-6) + 1e-30;
        let yn = norm(&y) * (1.0 + 1e-6);
        if !(xn.is_finite() && yn.is_finite() && fixed.is_finite()) {
            return None;
        }
        let (bpr, k) = (self.cols / 32, self.dirs.len());
        let mut ub = vec![0f32; self.rows];
        par_runs(&mut ub, |start, part| {
            let end = start + part.len();
            let rows = &self.sketch[start * bpr..end * bpr];
            if self.packed {
                self.kernel.q4_0_packed_rows(rows, xq, 1, part);
            } else {
                self.kernel.q4_0_rows(rows, xq, 1, part);
            }
            for (o, i) in part.iter_mut().zip(start..) {
                let coarse = *o;
                let mut p = 0f64;
                for (a, b) in self.proj[i * k..(i + 1) * k].iter().zip(&c) {
                    p += f64::from(*a) * b;
                }
                let b = f64::from(coarse)
                    + p * f64::from(self.unit[i])
                    + f64::from(self.rest[i]) * yn
                    + fixed;
                // The sum above is in f64; this covers it and the cast.
                *o = (b + b.abs() * 1e-12) as f32;
                *o = o.next_up();
            }
        });
        Some(ub)
    }

    /// Exact logits of `rows`, read from the source.
    fn score(&self, rows: &[u32], xq: &[Q8Block]) -> Result<Vec<(u32, f32)>, String> {
        let rb = self.cols / 32 * RB;
        let one = |part: &[u32]| -> Result<Vec<(u32, f32)>, String> {
            let mut buf = vec![0u8; rb];
            part.iter()
                .map(|r| {
                    self.source
                        .read_at(u64::from(*r) * rb as u64, &mut buf)
                        .map_err(|e| format!("reading a head row: {e}"))?;
                    Ok((*r, q8_0_row_dot(&buf, xq)))
                })
                .collect()
        };
        if rows.len() < 64 {
            return one(rows);
        }
        std::thread::scope(|s| {
            let hs: Vec<_> = rows
                .chunks(rows.len().div_ceil(threads()))
                .map(|p| s.spawn(move || one(p)))
                .collect();
            let mut out = Vec::with_capacity(rows.len());
            for h in hs {
                out.extend(h.join().map_err(|_| "a worker panicked".to_string())??);
            }
            Ok(out)
        })
    }

    /// Every logit, streaming the head in chunks (the fallback).
    pub fn all_logits(&self, xq: &[Q8Block]) -> Result<Vec<f32>, String> {
        let rb = self.cols / 32 * RB;
        let mut out = vec![0f32; self.rows];
        let failed = std::sync::Mutex::new(None);
        par_runs(&mut out, |start, part| {
            let mut buf = vec![0u8; 256 * rb];
            for (ci, c) in part.chunks_mut(256).enumerate() {
                let b = &mut buf[..c.len() * rb];
                if let Err(e) = self.source.read_at(((start + ci * 256) * rb) as u64, b) {
                    if let Ok(mut f) = failed.lock() {
                        *f = Some(e.to_string());
                    }
                    return;
                }
                self.kernel.q8_0_rows(b, xq, 1, c);
            }
        });
        match failed.into_inner() {
            Ok(None) => Ok(out),
            Ok(Some(e)) => Err(format!("reading the head: {e}")),
            Err(_) => Err("a worker panicked".into()),
        }
    }

    fn threshold(best: &[f32], keep: Keep) -> f32 {
        match keep {
            Keep::Greedy => best.first().copied(),
            Keep::TopK(k) => k.checked_sub(1).and_then(|i| best.get(i)).copied(),
            Keep::MinP { min_p, temperature } => best
                .first()
                // Lowered by a few ulps: the caller applies its own exact filter afterwards.
                .map(|m| m + temperature * min_p.ln() - (m.abs() + 1.0) * 1e-6),
        }
        .unwrap_or(f32::NEG_INFINITY)
    }

    /// Exact logits of the tokens `keep` asks for, by ascending index.
    pub fn select(&self, x: &[f32], keep: Keep) -> Result<(Vec<(u32, f32)>, HeadStats), String> {
        if x.len() != self.cols {
            return Err(format!("input has {} values, not {}", x.len(), self.cols));
        }
        let xq = quantize_row_q8_0(x);
        let full = |stats: HeadStats| -> Result<(Vec<(u32, f32)>, HeadStats), String> {
            let l = self.all_logits(&xq)?;
            let mut best = l.clone();
            best.sort_unstable_by(|a, b| b.total_cmp(a));
            let t = Self::threshold(&best, keep);
            // `!(v < t)` keeps every row when the threshold is NaN.
            let out = (0u32..)
                .zip(l)
                .filter(|(_, v)| !matches!(v.partial_cmp(&t), Some(std::cmp::Ordering::Less)));
            Ok((
                out.collect(),
                HeadStats {
                    rows_read: stats.rows_read + self.rows,
                    full_scan: true,
                },
            ))
        };
        let Some(ub) = self.bounds(&xq) else {
            return full(HeadStats::default());
        };
        // Seeds: the rows with the largest bounds give a first exact threshold.
        let seeds = match keep {
            Keep::TopK(k) => k.max(4),
            _ => 4,
        };
        let by_bound =
            |a: &u32, b: &u32| ub[*b as usize].total_cmp(&ub[*a as usize]).then(a.cmp(b));
        if seeds > self.rows / 8 {
            return full(HeadStats::default());
        }
        let first = top_rows(&ub, seeds);
        let mut found = self.score(&first, &xq)?;
        let mut best: Vec<f32> = found.iter().map(|f| f.1).collect();
        best.sort_unstable_by(|a, b| b.total_cmp(a));
        let mut t = Self::threshold(&best, keep);
        let mut left: Vec<u32> = Vec::new();
        for (r, u) in (0u32..).zip(&ub) {
            if *u >= t && !first.contains(&r) {
                left.push(r);
            }
        }
        let stats = |n| HeadStats {
            rows_read: n,
            full_scan: false,
        };
        if t.is_nan() || left.len() > self.rows / 8 {
            return full(stats(seeds));
        }
        left.sort_unstable_by(by_bound);
        // Best bounds first, in growing batches: every batch can raise the threshold.
        let (mut at, mut batch) = (0, 32);
        while at < left.len() && ub[left[at] as usize] >= t {
            let end = (at + batch).min(left.len());
            let live = left[at..end].partition_point(|r| ub[*r as usize] >= t);
            let more = self.score(&left[at..at + live], &xq)?;
            best.extend(more.iter().map(|f| f.1));
            best.sort_unstable_by(|a, b| b.total_cmp(a));
            found.extend(more);
            t = Self::threshold(&best, keep);
            at += live;
            batch *= 2;
        }
        let n = found.len();
        found.retain(|f| f.1 >= t);
        found.sort_unstable_by_key(|f| f.0);
        Ok((found, stats(n)))
    }

    /// The token greedy decoding picks: largest logit, lowest index on ties.
    pub fn greedy(&self, x: &[f32]) -> Result<(usize, HeadStats), String> {
        let (kept, stats) = self.select(x, Keep::Greedy)?;
        let mut best = kept.first().copied().unwrap_or((0, f32::NAN));
        for k in &kept {
            if k.1 > best.1 {
                best = *k;
            }
        }
        Ok((best.0 as usize, stats))
    }
}

/// Up to `k` orthonormal directions that hold most of the energy of `states` (head inputs), by
/// orthogonal iteration. Any choice is safe; a good one leaves fewer rows to read.
pub fn directions(states: &[Vec<f32>], k: usize) -> Vec<Vec<f32>> {
    let Some(n) = states.first().map(Vec::len) else {
        return Vec::new();
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let xs: Vec<Vec<f64>> = states
        .iter()
        .filter(|s| s.len() == n && s.iter().all(|v| v.is_finite()))
        .map(|s| s.iter().map(|v| f64::from(*v)).collect())
        .collect();
    let mut v: Vec<Vec<f64>> = xs.iter().take(k).cloned().collect();
    for _ in 0..12 {
        for d in &mut v {
            let mut next = vec![0f64; n];
            for x in &xs {
                let a = dot(x, d);
                next.iter_mut().zip(x).for_each(|(o, e)| *o += a * e);
            }
            *d = next;
        }
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for mut d in v {
            let before = dot(&d, &d).sqrt();
            for _ in 0..2 {
                for b in &basis {
                    let a = dot(&d, b);
                    d.iter_mut().zip(b).for_each(|(o, e)| *o -= a * e);
                }
            }
            let len = dot(&d, &d).sqrt();
            if len.is_finite() && len > 1e-9 * before && len > 0.0 {
                d.iter_mut().for_each(|o| *o /= len);
                basis.push(d);
            }
        }
        v = basis;
    }
    v.iter()
        .map(|d| d.iter().map(|e| *e as f32).collect())
        .collect()
}

/// Head inputs of `tokens` run as one sequence, to feed [`directions`].
pub fn states(
    m: &super::Qwen2Model,
    tokens: &[usize],
    path: Path<'_>,
) -> Result<Vec<Vec<f32>>, String> {
    let mut cache = m.new_cache(tokens.len())?;
    tokens
        .iter()
        .map(|t| m.forward_hidden(*t, &mut cache, path, None, None))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen2::argmax;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
        }
    }

    fn q8_row(v: &[f32]) -> Vec<u8> {
        quantize_row_q8_0(v)
            .iter()
            .flat_map(|b| {
                let d = b.d_bits.to_le_bytes();
                d.into_iter()
                    .chain(b.qs.iter().map(|q| *q as u8))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Random head and its independently quantized `Q4_0` twin.
    fn tables(rng: &mut Rng, rows: usize, cols: usize, dup: bool) -> (Vec<u8>, Matrix) {
        let mut raw = Vec::new();
        let mut blocks = Vec::new();
        let mut prev: Vec<f32> = Vec::new();
        for r in 0..rows {
            let v: Vec<f32> = if dup && r % 3 == 1 {
                prev.clone()
            } else {
                (0..cols).map(|_| rng.f() * rng.f() * 0.1).collect()
            };
            let b = q8_row(&v);
            blocks.extend(b.as_chunks::<RB>().0.iter().map(|b| sketch_block(b)));
            raw.extend(b);
            prev = v;
        }
        (raw, Matrix::Q4_0 { rows, cols, blocks })
    }

    fn full(raw: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let xq = quantize_row_q8_0(x);
        raw.chunks(cols / 32 * RB)
            .map(|r| q8_0_row_dot(r, &xq))
            .collect()
    }

    fn check<S: RowSource>(h: &LeanHead<'_, S>, raw: &[u8], cols: usize, x: &[f32]) -> HeadStats {
        let want = full(raw, cols, x);
        let (got, stats) = h.greedy(x).unwrap();
        assert_eq!(got, argmax(&want));
        for keep in [
            Keep::Greedy,
            Keep::TopK(1),
            Keep::TopK(7),
            Keep::TopK(want.len() + 5),
            Keep::MinP {
                min_p: 0.05,
                temperature: 0.8,
            },
        ] {
            let (kept, _) = h.select(x, keep).unwrap();
            let mut s = want.clone();
            s.sort_unstable_by(|a, b| b.total_cmp(a));
            let t = LeanHead::<Vec<u8>>::threshold(&s, keep);
            let expect: Vec<(u32, u32)> = (0u32..)
                .zip(&want)
                .filter(|(_, v)| **v >= t)
                .map(|(i, v)| (i, v.to_bits()))
                .collect();
            let kept: Vec<(u32, u32)> = kept.iter().map(|(i, v)| (*i, v.to_bits())).collect();
            assert_eq!(kept, expect, "{keep:?}");
        }
        stats
    }

    #[test]
    fn same_tokens_and_logit_bits_as_the_full_head_on_random_tables() {
        let mut rng = Rng(0x5EED_1234_ABCD_0001);
        let mut skipped = 0;
        for (rows, cols, k, dup) in [
            (1usize, 32usize, 0usize, false),
            (5, 32, 1, false),
            (300, 64, 4, true),
            (2000, 128, 8, false),
            (2000, 128, 0, true),
        ] {
            let (raw, embd) = tables(&mut rng, rows, cols, dup);
            let dirs: Vec<Vec<f32>> = (0..k)
                .map(|_| (0..cols).map(|_| rng.f()).collect())
                .collect();
            let none = Matrix::F32 {
                rows: 0,
                cols: 0,
                data: Vec::new(),
            };
            let twin = LeanHead::build(raw.clone(), rows, cols, &embd, dirs.clone()).unwrap();
            let own = LeanHead::build(raw.clone(), rows, cols, &none, dirs).unwrap();
            assert_eq!(
                own.resident_bytes() - twin.resident_bytes(),
                rows * cols / 32 * 18
            );
            for case in 0..40 {
                // Half of the inputs point at a row, as real states do; the rest are noise.
                let mut x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
                if case % 2 == 0 {
                    let mut w = vec![0f32; cols];
                    embd.row(rng.next() as usize % rows, &mut w);
                    x.iter_mut()
                        .zip(&w)
                        .for_each(|(a, b)| *a = *a * 0.2 + b * 30.0);
                }
                let s = check(&twin, &raw, cols, &x);
                check(&own, &raw, cols, &x);
                if !s.full_scan {
                    skipped += rows - s.rows_read;
                }
            }
        }
        assert!(
            skipped > 20_000,
            "the bound never skipped anything: {skipped}"
        );
    }

    #[test]
    fn a_wrong_sketch_or_bad_directions_cost_reads_but_not_correctness() {
        let mut rng = Rng(77);
        let (rows, cols) = (600, 64);
        let (raw, _) = tables(&mut rng, rows, cols, false);
        let (_, stranger) = tables(&mut rng, rows, cols, false);
        let huge = vec![vec![1e6f32; cols], vec![1e6f32; cols], vec![0f32; cols]];
        let h = LeanHead::build(raw.clone(), rows, cols, &stranger, huge).unwrap();
        for _ in 0..20 {
            let x: Vec<f32> = (0..cols).map(|_| rng.f() * 5.0).collect();
            check(&h, &raw, cols, &x);
        }
    }

    #[test]
    fn every_bound_holds_and_is_tight_when_the_directions_span_the_space() {
        let mut rng = Rng(0xB0B);
        let (rows, cols) = (400, 32);
        let (raw, embd) = tables(&mut rng, rows, cols, false);
        for k in [0usize, 8, 32] {
            let axes = (0..k)
                .map(|i| (0..cols).map(|c| f32::from(u8::from(c == i))).collect())
                .collect();
            let h = LeanHead::build(raw.clone(), rows, cols, &embd, axes).unwrap();
            for _ in 0..50 {
                let x: Vec<f32> = (0..cols).map(|_| rng.f() * 9.0).collect();
                let ub = h.bounds(&quantize_row_q8_0(&x)).unwrap();
                let scale = x.iter().map(|v| v * v).sum::<f32>().sqrt() * h.norm as f32;
                for (u, l) in ub.iter().zip(full(&raw, cols, &x)) {
                    assert!(*u >= l, "bound {u} below logit {l}");
                    assert!(k < 32 || u - l < 2e-3 * scale, "{u} vs {l}");
                }
            }
        }
    }

    #[test]
    fn degenerate_inputs_fall_back_or_fail_cleanly() {
        let mut rng = Rng(3);
        let (rows, cols) = (700, 32);
        let (mut raw, embd) = tables(&mut rng, rows, cols, false);
        let h = LeanHead::build(raw.clone(), rows, cols, &embd, Vec::new()).unwrap();
        // All logits tie at zero: lowest index wins, as with the full head.
        assert_eq!(h.greedy(&vec![0f32; cols]).unwrap().0, 0);
        // An overflowing input scale becomes infinite: the answer still matches the full head.
        let x = vec![1e38f32; cols];
        let (got, s) = h.greedy(&x).unwrap();
        assert!(s.full_scan);
        assert_eq!(got, argmax(&full(&raw, cols, &x)));
        assert!(h.greedy(&[0.0; 3]).is_err());
        // Truncated source and non-finite weights are errors, not panics.
        assert!(
            LeanHead::build(raw[..raw.len() - 1].to_vec(), rows, cols, &embd, Vec::new()).is_err()
        );
        raw[1] = 0x7C;
        assert!(LeanHead::build(raw.clone(), rows, cols, &embd, Vec::new()).is_err());
        assert!(LeanHead::build(raw, rows, 33, &embd, Vec::new()).is_err());
    }

    #[test]
    fn directions_are_orthonormal_and_capture_a_planted_axis() {
        let mut rng = Rng(9);
        let axis: Vec<f32> = (0..64).map(|i| if i == 5 { 10.0 } else { 0.0 }).collect();
        let xs: Vec<Vec<f32>> = (0..50)
            .map(|_| axis.iter().map(|a| a + rng.f()).collect())
            .collect();
        let v = directions(&xs, 4);
        assert_eq!(v.len(), 4);
        assert!(v[0][5].abs() > 0.95);
        for i in 0..4 {
            for j in 0..4 {
                let d: f32 = v[i].iter().zip(&v[j]).map(|(a, b)| a * b).sum();
                assert!((d - f32::from(u8::from(i == j))).abs() < 1e-4);
            }
        }
        assert!(directions(&[], 4).is_empty());
        assert_eq!(directions(&[vec![0.0; 8]], 4).len(), 0);
    }
}
