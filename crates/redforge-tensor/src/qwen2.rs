//! Minimal Qwen2 (Qwen2.5) CPU runner over GGUF weights, for Phase 3 parity in CI.
//!
//! - Weights load from a [`GgufFile`] into RAM as `Q4_0` blocks, raw `Q8_0` blocks or `f32`.
//! - Two paths share all the non-matmul code (RMSNorm, NEOX RoPE, grouped-query attention with a
//!   KV cache, SwiGLU):
//!   - [`Path::Optimized`]: activations quantized to `Q8_0`, `Q4_0 × Q8_0` through a
//!     [`ComputeBackend`] (e.g. [`crate::CpuSwarBackend`]).
//!   - [`Path::Reference`]: weights dequantized row by row and dotted with `f32` activations in
//!     `f64` (golden oracle for the kernel path).
//! - [`Tokenizer`]: byte-level BPE from the GGUF vocabulary and merges, with Qwen2's
//!   pre-tokenizer regex (contractions, letters, single digits, punctuation, newlines, spaces).
//! - Zero `unsafe`; rows are split across a persistent thread pool ([`with_pool`]) or, without
//!   one, `std::thread::scope`. The token embedding can stay in the file
//!   ([`Qwen2Model::stream_embedding`]).

use crate::gguf::{
    GgmlType, GgufFile, GgufLimits, GgufValue, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, TensorInfo,
    decode_q4_0, quantize_row_q8_0,
};
use crate::{ComputeBackend, Q4Block, Q8Block, f16_to_f32, packed, q8_0_row_dot};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

#[cfg(test)]
mod exact_study;
pub mod lean_head;
mod letters;

/// Which matmul path a forward pass uses.
#[derive(Clone, Copy)]
pub enum Path<'a> {
    Optimized(&'a dyn ComputeBackend),
    /// Like `Optimized`, except that the `attn_output` input stays `f32` (reference matmul),
    /// the most quantization-sensitive site measured on Qwen2.5-0.5B.
    Mixed(&'a dyn ComputeBackend),
    Reference,
}

/// Hyper-parameters read from `qwen2.*` metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen2Config {
    pub n_layer: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
}

/// A weight matrix `rows × cols` (GGUF `ne[1] × ne[0]`).
pub enum Matrix {
    Q4_0 {
        rows: usize,
        cols: usize,
        blocks: Vec<Q4Block>,
    },
    /// [`Self::Q4_0`] after [`Self::pack`]: the same bytes in another order.
    Q4_0Packed {
        rows: usize,
        cols: usize,
        blocks: Vec<Q4Block>,
    },
    Q8_0 {
        rows: usize,
        cols: usize,
        raw: Vec<u8>,
    },
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
}

/// Splits `buf` (`n` outputs per row, stored together) into one run of rows per core and calls
/// `f(first_row, run)` on each; serial below 512 rows.
fn par_chunks(buf: &mut [f32], n: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = buf.len() / n;
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1)
        .min(16);
    if threads <= 1 || rows < 512 {
        f(0, buf);
        return;
    }
    let chunk_rows = rows.div_ceil(threads).next_multiple_of(packed::ROWS);
    std::thread::scope(|s| {
        for (ci, part) in buf.chunks_mut(chunk_rows * n).enumerate() {
            let f = &f;
            s.spawn(move || f(ci * chunk_rows, part));
        }
    });
}

/// `[rows][n]` to `[n][rows]`.
fn transpose_into(by_row: &[f32], rows: usize, n: usize, out: &mut [f32]) {
    for r in 0..rows {
        for p in 0..n {
            out[p * rows + r] = by_row[r * n + p];
        }
    }
}

fn q8_row_dot_f64(row: &[u8], x: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (bi, b) in row.as_chunks::<34>().0.iter().enumerate() {
        let d = f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let xs = &x[bi * 32..bi * 32 + 32];
        let mut s = 0.0f64;
        for (q, xv) in b[2..].iter().zip(xs) {
            s += f64::from(*q as i8) * f64::from(*xv);
        }
        acc += s * d;
    }
    acc
}

fn q4_row_dot_f64(blocks: &[Q4Block], x: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (bi, b) in blocks.iter().enumerate() {
        let d = f64::from(f16_to_f32(b.d_bits));
        let xs = &x[bi * 32..bi * 32 + 32];
        let mut s = 0.0f64;
        for (j, q) in b.qs.iter().enumerate() {
            s += (f64::from(q & 0x0F) - 8.0) * f64::from(xs[j]);
            s += (f64::from(q >> 4) - 8.0) * f64::from(xs[16 + j]);
        }
        acc += s * d;
    }
    acc
}

impl Matrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::Q4_0 { rows, .. }
            | Self::Q4_0Packed { rows, .. }
            | Self::Q8_0 { rows, .. }
            | Self::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q4_0 { cols, .. }
            | Self::Q4_0Packed { cols, .. }
            | Self::Q8_0 { cols, .. }
            | Self::F32 { cols, .. } => *cols,
        }
    }

    /// Bytes held in RAM.
    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::Q4_0 { blocks, .. } | Self::Q4_0Packed { blocks, .. } => blocks.len() * 18,
            Self::Q8_0 { raw, .. } => raw.len(),
            Self::F32 { data, .. } => data.len() * 4,
        }
    }

    /// Reorders a `Q4_0` matrix for the kernels that read eight rows at once
    /// ([`crate::ComputeBackend::q4_0_packed_rows`]). Same bytes, same RAM, same results; the
    /// other kinds stay as they are.
    pub fn pack(&mut self) {
        if let Self::Q4_0 { rows, cols, blocks } = self {
            let mut blocks = std::mem::take(blocks);
            packed::pack(&mut blocks, *cols / 32);
            *self = Self::Q4_0Packed {
                rows: *rows,
                cols: *cols,
                blocks,
            };
        }
    }

    fn load<R: Read + Seek>(
        g: &GgufFile,
        r: &mut R,
        t: &TensorInfo,
        lim: &GgufLimits,
    ) -> Result<Self, String> {
        if t.dims.len() != 2 {
            return Err(format!("{} is not a matrix", t.name));
        }
        let cols = usize::try_from(t.dims[0]).map_err(|e| e.to_string())?;
        let rows = usize::try_from(t.dims[1]).map_err(|e| e.to_string())?;
        Ok(match t.ggml_type {
            GgmlType::Q4_0 => Self::Q4_0 {
                rows,
                cols,
                blocks: g.read_q4_0_blocks(r, t, lim).map_err(|e| e.to_string())?,
            },
            GgmlType::Q8_0 => Self::Q8_0 {
                rows,
                cols,
                raw: g.read_tensor_bytes(r, t, lim).map_err(|e| e.to_string())?,
            },
            GgmlType::F32 => Self::F32 {
                rows,
                cols,
                data: g.read_f32(r, t, lim).map_err(|e| e.to_string())?,
            },
            other => {
                return Err(format!(
                    "{}: type {} is not supported by the runner",
                    t.name,
                    other.id()
                ));
            }
        })
    }

    /// Whether `path` needs this matrix's input quantized to `Q8_0`.
    fn wants_q8(&self, path: Path<'_>) -> bool {
        matches!(
            (self, path),
            (
                Self::Q4_0 { .. } | Self::Q4_0Packed { .. } | Self::Q8_0 { .. },
                Path::Optimized(_) | Path::Mixed(_)
            )
        )
    }

    /// One output element: row `r` dotted with the input. `xq` must be the `Q8_0` form of `x`
    /// whenever [`Self::wants_q8`] is true.
    fn row_dot(&self, r: usize, x: &[f32], xq: &[Q8Block], path: Path<'_>) -> f32 {
        let cols = self.cols();
        match (self, path) {
            (Self::Q4_0 { blocks, .. }, Path::Optimized(backend) | Path::Mixed(backend)) => {
                let bpr = cols / 32;
                backend.q4_0_dequant_dot(&blocks[r * bpr..(r + 1) * bpr], xq)
            }
            (Self::Q4_0 { blocks, .. }, Path::Reference) => {
                let bpr = cols / 32;
                q4_row_dot_f64(&blocks[r * bpr..(r + 1) * bpr], x) as f32
            }
            (Self::Q4_0Packed { blocks, .. }, _) => {
                let row = Self::Q4_0 {
                    rows: 1,
                    cols,
                    blocks: packed::unpacked(blocks, cols / 32, r, 1),
                };
                row.row_dot(0, x, xq, path)
            }
            // Integer Q8_0 x Q8_0, as ggml does on CPU: one i32 sum per block, one scale multiply.
            (Self::Q8_0 { raw, .. }, Path::Optimized(_) | Path::Mixed(_)) => {
                let rb = cols / 32 * Q8_0_BLOCK_BYTES as usize;
                q8_0_row_dot(&raw[r * rb..(r + 1) * rb], xq)
            }
            (Self::Q8_0 { raw, .. }, Path::Reference) => {
                let rb = cols / 32 * Q8_0_BLOCK_BYTES as usize;
                q8_row_dot_f64(&raw[r * rb..(r + 1) * rb], x) as f32
            }
            (Self::F32 { data, .. }, _) => data[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(w, v)| f64::from(*w) * f64::from(*v))
                .sum::<f64>() as f32,
        }
    }

    /// `out[i * n + p] = row (start + i) · xs[p]`, with the same contract as [`Self::row_dot`].
    fn rows_dots(
        &self,
        start: usize,
        xs: &[f32],
        xqs: &[Q8Block],
        n: usize,
        path: Path<'_>,
        out: &mut [f32],
    ) {
        let (cols, bpr) = (self.cols(), self.cols() / 32);
        let end = start + out.len() / n;
        if let Path::Optimized(b) | Path::Mixed(b) = path {
            match self {
                Self::Q4_0 { blocks, .. } => {
                    return b.q4_0_rows(&blocks[start * bpr..end * bpr], xqs, n, out);
                }
                // Whole groups only; the callers split the rows that way, or one row at a time.
                Self::Q4_0Packed { blocks, .. } if start.is_multiple_of(packed::ROWS) => {
                    return b.q4_0_packed_rows(&blocks[start * bpr..], xqs, n, out);
                }
                Self::Q4_0Packed { .. } => {}
                Self::Q8_0 { raw, .. } => {
                    let rb = bpr * Q8_0_BLOCK_BYTES as usize;
                    return b.q8_0_rows(&raw[start * rb..end * rb], xqs, n, out);
                }
                Self::F32 { .. } => {}
            }
        }
        for (r, dst) in out.chunks_mut(n).enumerate() {
            for (p, o) in dst.iter_mut().enumerate() {
                let xq = if xqs.is_empty() {
                    xqs
                } else {
                    &xqs[p * bpr..(p + 1) * bpr]
                };
                *o = self.row_dot(start + r, &xs[p * cols..(p + 1) * cols], xq, path);
            }
        }
    }

    /// `out[p * rows + r] = W[r] · xs[p]` for `n` inputs stored back to back. Each weight row is
    /// read from memory once for all `n` inputs, so weight traffic per input falls by `n`.
    /// Rows are split over freshly spawned scoped threads.
    pub fn matmul(
        &self,
        xs: &[f32],
        xqs: Option<&[Q8Block]>,
        n: usize,
        path: Path<'_>,
        out: &mut [f32],
    ) {
        let owned;
        let xqs: &[Q8Block] = match xqs {
            Some(q) => q,
            None if self.wants_q8(path) => {
                owned = quantize_row_q8_0(xs);
                &owned
            }
            None => &[],
        };
        let rows = self.rows();
        if n == 1 {
            par_chunks(out, 1, |start, run| {
                self.rows_dots(start, xs, xqs, 1, path, run)
            });
            return;
        }
        let mut by_row = vec![0.0f32; rows * n];
        par_chunks(&mut by_row, n, |start, run| {
            self.rows_dots(start, xs, xqs, n, path, run)
        });
        transpose_into(&by_row, rows, n, out);
    }

    /// `out = W · x`.
    pub fn matvec(&self, x: &[f32], xq: Option<&[Q8Block]>, path: Path<'_>, out: &mut [f32]) {
        self.matmul(x, xq, 1, path, out);
    }

    /// Dequantized row `r` (embedding lookup).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let cols = self.cols();
        match self {
            Self::Q4_0 { blocks, .. } => {
                let bpr = cols / 32;
                for (bi, b) in blocks[r * bpr..(r + 1) * bpr].iter().enumerate() {
                    let d = f16_to_f32(b.d_bits);
                    for (j, q) in b.qs.iter().enumerate() {
                        out[bi * 32 + j] = (f32::from(q & 0x0F) - 8.0) * d;
                        out[bi * 32 + 16 + j] = (f32::from(q >> 4) - 8.0) * d;
                    }
                }
            }
            Self::Q4_0Packed { blocks, .. } => Self::Q4_0 {
                rows: 1,
                cols,
                blocks: packed::unpacked(blocks, cols / 32, r, 1),
            }
            .row(0, out),
            Self::Q8_0 { raw, .. } => {
                let rb = cols / 32 * Q8_0_BLOCK_BYTES as usize;
                for (bi, b) in raw[r * rb..(r + 1) * rb]
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for (j, q) in b[2..].iter().enumerate() {
                        out[bi * 32 + j] = f32::from(*q as i8) * d;
                    }
                }
            }
            Self::F32 { data, .. } => out.copy_from_slice(&data[r * cols..(r + 1) * cols]),
        }
    }
}

/// One slice of rows for a pool worker, for `n` inputs stored back to back.
struct Job<'s> {
    m: MatRef<'s>,
    x: Arc<[f32]>,
    xq: Arc<[Q8Block]>,
    n: usize,
    path: Path<'s>,
    start: usize,
    end: usize,
}

/// Worker threads that live for a whole decode, so a matmul costs two channel hops per worker
/// instead of spawning threads (measured on a 4-core box: ~80 µs per 4-thread spawn, and a
/// Qwen2.5-0.5B token runs 169 matmuls; +20% tok/s in the same CI run). Safe Rust: workers
/// borrow the weights for the scope of [`with_pool`] and get the input as a shared copy.
///
/// The calling thread is one of the threads: it computes the last share of the rows itself. Waiting
/// sides look at their channel for a few microseconds before they sleep, because the next matmul
/// of the same token is usually that close and waking a sleeping thread costs more than that.
pub struct Pool<'s> {
    jobs: Vec<mpsc::Sender<Job<'s>>>,
    done: mpsc::Receiver<(usize, Vec<f32>)>,
    spin: Duration,
}

/// How long a pool thread looks for work before it sleeps, unless told otherwise.
pub const POOL_SPIN: Duration = Duration::from_micros(50);

/// `recv` that polls for up to `spin` before it blocks.
fn recv_spinning<T>(rx: &mpsc::Receiver<T>, spin: Duration) -> Option<T> {
    if !spin.is_zero() {
        let start = Instant::now();
        loop {
            for _ in 0..32 {
                match rx.try_recv() {
                    Ok(v) => return Some(v),
                    Err(mpsc::TryRecvError::Disconnected) => return None,
                    Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
                }
            }
            if start.elapsed() >= spin {
                break;
            }
        }
    }
    rx.recv().ok()
}

impl<'s> Pool<'s> {
    pub fn threads(&self) -> usize {
        self.jobs.len() + 1
    }

    /// `out = W · x`, rows split across the workers (serial below 512 rows).
    pub fn matvec(
        &self,
        m: &'s Matrix,
        x: &[f32],
        xq: Option<&[Q8Block]>,
        path: Path<'s>,
        out: &mut [f32],
    ) {
        self.matmul(m, x, xq, 1, path, out);
    }

    /// [`Matrix::matmul`] on the pool: `out[p * rows + r] = W[r] · xs[p]`.
    pub fn matmul(
        &self,
        m: &'s Matrix,
        xs: &[f32],
        xqs: Option<&[Q8Block]>,
        n: usize,
        path: Path<'s>,
        out: &mut [f32],
    ) {
        self.matmul_ref(MatRef::Borrowed(m), xs, xqs, n, path, out);
    }

    /// [`Self::matmul`] on a borrowed or a just-read matrix.
    pub fn matmul_ref(
        &self,
        mr: MatRef<'s>,
        xs: &[f32],
        xqs: Option<&[Q8Block]>,
        n: usize,
        path: Path<'s>,
        out: &mut [f32],
    ) {
        let m = mr.get();
        let owned;
        let xqs: &[Q8Block] = match xqs {
            Some(q) => q,
            None if m.wants_q8(path) => {
                owned = quantize_row_q8_0(xs);
                &owned
            }
            None => &[],
        };
        let rows = m.rows();
        let mut by_row = vec![0.0f32; rows * n];
        if rows < 512 || self.jobs.is_empty() {
            m.rows_dots(0, xs, xqs, n, path, &mut by_row);
        } else {
            let x: Arc<[f32]> = Arc::from(xs);
            let xq: Arc<[Q8Block]> = Arc::from(xqs);
            let chunk = rows.div_ceil(self.threads()).next_multiple_of(packed::ROWS);
            let mut sent = 0;
            for (i, tx) in self.jobs.iter().enumerate() {
                let start = i * chunk;
                if start >= rows {
                    break;
                }
                let job = Job {
                    m: mr.clone(),
                    x: Arc::clone(&x),
                    xq: Arc::clone(&xq),
                    n,
                    path,
                    start,
                    end: (start + chunk).min(rows),
                };
                if tx.send(job).is_ok() {
                    sent += 1;
                }
            }
            let own = (self.jobs.len() * chunk).min(rows);
            m.rows_dots(own, xs, xqs, n, path, &mut by_row[own * n..]);
            let mut filled = (rows - own) * n;
            for _ in 0..sent {
                if let Some((start, vals)) = recv_spinning(&self.done, self.spin) {
                    filled += vals.len();
                    by_row[start * n..start * n + vals.len()].copy_from_slice(&vals);
                }
            }
            // A worker can only be gone if it panicked; finish its rows here rather than return holes.
            if filled != rows * n {
                m.rows_dots(0, &x, &xq, n, path, &mut by_row);
            }
        }
        if n == 1 {
            out.copy_from_slice(&by_row);
        } else {
            transpose_into(&by_row, rows, n, out);
        }
    }
}

/// Runs `f` with a pool of `threads` threads, the caller included (0 = one per available core, at
/// most 16).
pub fn with_pool<'s, R>(threads: usize, f: impl FnOnce(&Pool<'s>) -> R) -> R {
    with_pool_spin(threads, POOL_SPIN, f)
}

/// [`with_pool`] with its own polling time; zero sleeps at once, as an idle machine prefers.
pub fn with_pool_spin<'s, R>(threads: usize, spin: Duration, f: impl FnOnce(&Pool<'s>) -> R) -> R {
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(16)
    } else {
        threads.min(64)
    };
    std::thread::scope(|s| {
        let (done_tx, done_rx) = mpsc::channel();
        let mut jobs = Vec::with_capacity(threads);
        for _ in 1..threads {
            let (tx, rx) = mpsc::channel::<Job<'s>>();
            let done_tx = done_tx.clone();
            s.spawn(move || {
                while let Some(job) = recv_spinning(&rx, spin) {
                    let mut vals = vec![0.0f32; (job.end - job.start) * job.n];
                    job.m
                        .get()
                        .rows_dots(job.start, &job.x, &job.xq, job.n, job.path, &mut vals);
                    if done_tx.send((job.start, vals)).is_err() {
                        break;
                    }
                }
            });
            jobs.push(tx);
        }
        drop(done_tx);
        let pool = Pool {
            jobs,
            done: done_rx,
            spin,
        };
        f(&pool)
    })
}

/// The matrix a matmul runs on: borrowed from the model, or a copy just read from the file.
#[derive(Clone)]
pub enum MatRef<'s> {
    Borrowed(&'s Matrix),
    Shared(Arc<Matrix>),
}

impl MatRef<'_> {
    pub fn get(&self) -> &Matrix {
        match self {
            Self::Borrowed(m) => m,
            Self::Shared(m) => m,
        }
    }
}

/// The GGUF file, shared by every tensor that stays in it.
type SharedSource = Arc<Mutex<Box<dyn ReadSeek>>>;

/// What [`Qwen2Model::load_streaming`] leaves in the file instead of loading into RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Streaming {
    /// The token embedding (one row read per token). A tied head must also stream.
    pub embedding: bool,
    /// The seven matrices of every layer (each read whole by its matmul).
    pub layers: bool,
    /// The LM head, read in blocks of rows per token, so it is never whole in RAM.
    pub head: bool,
}

/// Describes tensor `name` in the file as a [`DiskMatrix`], checking that it is a supported
/// `rows × cols` matrix. Reads nothing; the header already checked that the data is in the file.
fn disk_matrix(
    g: &GgufFile,
    src: &SharedSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<DiskMatrix, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if t.dims != [cols as u64, rows as u64] {
        return Err(format!("{name}: shape {:?} != {rows}x{cols}", t.dims));
    }
    let bytes = tensor_bytes(t.ggml_type, rows, cols)?;
    let start = g
        .data_offset
        .checked_add(t.offset)
        .ok_or("tensor offset overflow")?;
    Ok(DiskMatrix {
        src: Arc::clone(src),
        start,
        ty: t.ggml_type,
        rows,
        cols,
        bytes,
    })
}

/// A matrix that stays in the GGUF file and is read whole each time it is used.
struct DiskMatrix {
    src: SharedSource,
    /// Absolute file offset of the tensor data.
    start: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    bytes: usize,
}

impl DiskMatrix {
    fn read(&self) -> Result<Matrix, String> {
        self.read_rows(0, self.rows)
    }

    /// Rows `r0..r1` as a matrix of `r1 - r0` rows.
    fn read_rows(&self, r0: usize, r1: usize) -> Result<Matrix, String> {
        if r0 > r1 || r1 > self.rows {
            return Err("row range outside the matrix".into());
        }
        let row_bytes = self.bytes / self.rows.max(1);
        let mut raw = vec![0u8; (r1 - r0) * row_bytes];
        {
            let mut f = self
                .src
                .lock()
                .map_err(|_| "weight reader poisoned".to_string())?;
            let at = self
                .start
                .checked_add((r0 * row_bytes) as u64)
                .ok_or("weight offset overflow")?;
            f.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
        }
        let (rows, cols) = (r1 - r0, self.cols);
        Ok(match self.ty {
            GgmlType::Q4_0 => {
                let mut blocks = Vec::with_capacity(rows * cols / 32);
                decode_q4_0(&raw, &mut blocks);
                Matrix::Q4_0 { rows, cols, blocks }
            }
            GgmlType::Q8_0 => Matrix::Q8_0 { rows, cols, raw },
            GgmlType::F32 => Matrix::F32 {
                rows,
                cols,
                data: raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            },
            _ => return Err("unsupported weight type".into()),
        })
    }
}

/// A layer weight: in RAM, or in the file ([`Qwen2Model::stream_weights`]).
enum Weight {
    Resident(Matrix),
    OnDisk(DiskMatrix),
}

impl Weight {
    /// The matrix to run on. On disk, this reads it (one tensor, never the whole model) and the
    /// copy is freed when the last matmul using it ends. The decode is the same code as the
    /// loader's, so results are bit-identical.
    fn get(&self) -> Result<MatRef<'_>, String> {
        match self {
            Self::Resident(m) => Ok(MatRef::Borrowed(m)),
            Self::OnDisk(d) => Ok(MatRef::Shared(Arc::new(d.read()?))),
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident(m) => m.resident_bytes(),
            Self::OnDisk(_) => 0,
        }
    }
}

/// Where a pass takes its layer matrices from.
enum Feed<'s> {
    /// Each matrix when its matmul needs it.
    Direct,
    /// A thread reads them ahead, in [`Layer::in_order`] order.
    Ahead(mpsc::Receiver<(&'s Weight, Result<MatRef<'s>, String>)>),
}

impl<'s> Feed<'s> {
    fn get(&self, w: &'s Weight) -> Result<MatRef<'s>, String> {
        match self {
            Self::Direct => w.get(),
            Self::Ahead(rx) => match rx.recv() {
                // The order is checked, so a matmul can never run on another matrix.
                Ok((sent, m)) if std::ptr::eq(sent, w) => m,
                Ok(_) => Err("layer matrices were read out of order".into()),
                Err(_) => Err("the weight reader stopped".into()),
            },
        }
    }
}

/// Bytes of one tensor of `ty` with `rows × cols` values, for the types the runner reads.
fn tensor_bytes(ty: GgmlType, rows: usize, cols: usize) -> Result<usize, String> {
    if matches!(ty, GgmlType::Q4_0 | GgmlType::Q8_0) && !cols.is_multiple_of(32) {
        return Err("quantized row length is not a multiple of 32".into());
    }
    let per_row = match ty {
        GgmlType::Q4_0 => cols / 32 * Q4_0_BLOCK_BYTES as usize,
        GgmlType::Q8_0 => cols / 32 * Q8_0_BLOCK_BYTES as usize,
        GgmlType::F32 => cols * 4,
        _ => return Err("unsupported weight type".into()),
    };
    per_row
        .checked_mul(rows)
        .ok_or_else(|| "tensor size overflow".into())
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    wo: Weight,
    ffn_norm: Vec<f32>,
    w_gate: Weight,
    w_up: Weight,
    w_down: Weight,
}

impl Layer {
    /// The matrices in the order a pass uses them.
    fn in_order(&self) -> [&Weight; 7] {
        [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        ]
    }
}

/// A seekable byte source that can move between threads (a `File`, or a `Cursor` in tests).
pub trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

/// Where the token embedding lives. The embedding is only ever read one row per token, so when
/// the LM head is a separate tensor it can stay in the GGUF file: one row (504 bytes for
/// Qwen2.5-0.5B) is read per token instead of keeping the whole table (73 MiB) in RAM.
enum Embedding {
    Resident(Matrix),
    OnDisk {
        src: SharedSource,
        /// Absolute file offset of row 0.
        start: u64,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
}

impl Embedding {
    /// Writes row `r`, decoded exactly as [`Matrix::row`] does, into `out`.
    fn row(&self, r: usize, out: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Resident(m) => {
                m.row(r, out);
                Ok(())
            }
            Self::OnDisk {
                src,
                start,
                ty,
                rows,
                cols,
                row_bytes,
            } => {
                if r >= *rows {
                    return Err(format!("token {r} is outside the embedding"));
                }
                let mut raw = vec![0u8; *row_bytes];
                {
                    let mut f = src
                        .lock()
                        .map_err(|_| "embedding reader poisoned".to_string())?;
                    let at = start
                        .checked_add((r as u64) * (*row_bytes as u64))
                        .ok_or("embedding offset overflow")?;
                    f.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
                    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
                }
                let one = match ty {
                    GgmlType::Q4_0 => {
                        let mut blocks = Vec::with_capacity(*cols / 32);
                        decode_q4_0(&raw, &mut blocks);
                        Matrix::Q4_0 {
                            rows: 1,
                            cols: *cols,
                            blocks,
                        }
                    }
                    GgmlType::Q8_0 => Matrix::Q8_0 {
                        rows: 1,
                        cols: *cols,
                        raw,
                    },
                    GgmlType::F32 => Matrix::F32 {
                        rows: 1,
                        cols: *cols,
                        data: raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect(),
                    },
                    _ => return Err("unsupported embedding type".into()),
                };
                one.row(0, out);
                Ok(())
            }
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident(m) => m.resident_bytes(),
            Self::OnDisk { .. } => 0,
        }
    }
}

/// Loaded Qwen2 weights.
pub struct Qwen2Model {
    pub cfg: Qwen2Config,
    embd: Embedding,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    /// `None` for a resident tied head or an evicted head.
    output: Option<Weight>,
    /// The file has its own head, and it was left on disk ([`Self::load_without_head`]).
    head_evicted: bool,
}

/// Per-sequence KV cache. It can sit on top of a frozen, shared prefix ([`KvCache::fork`]):
/// positions `0..base` are read from the prefix and only `base..max_len` are stored here, so N
/// sequences that share a prompt keep its K and V once instead of N times.
pub struct KvCache {
    /// Positions `base..max_len`, `kv_dim` values each, per layer.
    k: Vec<KvBuf>,
    v: Vec<KvBuf>,
    format: KvFormat,
    prefix: Option<Arc<KvCache>>,
    kv_dim: usize,
    /// First position stored in `k`/`v` (the prefix length).
    base: usize,
    max_len: usize,
    pub len: usize,
}

/// How the KV cache stores K and V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    /// Exact (the default).
    F32,
    /// Half the memory. **Lossy**: each value is rounded to the nearest `f16` (saturating at
    /// ±65504), so logits can change. An option, off by default.
    F16,
}

enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl KvBuf {
    fn new(format: KvFormat, n: usize) -> Self {
        match format {
            KvFormat::F32 => Self::F32(vec![0.0; n]),
            KvFormat::F16 => Self::F16(vec![0; n]),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(b) => b.len() * 4,
            Self::F16(b) => b.len() * 2,
        }
    }

    fn write(&mut self, at: usize, src: &[f32]) {
        match self {
            Self::F32(b) => b[at..at + src.len()].copy_from_slice(src),
            Self::F16(b) => {
                for (d, x) in b[at..at + src.len()].iter_mut().zip(src) {
                    *d = f32_to_f16_rne(*x);
                }
            }
        }
    }

    fn run(&self, n: usize) -> KvRun<'_> {
        match self {
            Self::F32(b) => KvRun::F32(&b[..n]),
            Self::F16(b) => KvRun::F16(&b[..n]),
        }
    }
}

/// A run of stored K or V values.
#[derive(Clone, Copy)]
enum KvRun<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

impl<'a> KvRun<'a> {
    /// Values `at..at + len`: borrowed for `F32`, decoded into `tmp` for `F16`.
    fn slice<'b>(&self, at: usize, len: usize, tmp: &'b mut [f32]) -> &'b [f32]
    where
        'a: 'b,
    {
        match *self {
            Self::F32(b) => &b[at..at + len],
            Self::F16(b) => {
                for (d, h) in tmp[..len].iter_mut().zip(&b[at..at + len]) {
                    *d = f16_to_f32(*h);
                }
                &tmp[..len]
            }
        }
    }
}

/// `f32` to IEEE binary16, rounding to nearest even. Finite values past ±65504 saturate to it,
/// infinities stay infinite and NaN stays NaN.
pub fn f32_to_f16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF;
    }
    let (m, shift) = if e > 0 {
        (mant, 13u32)
    } else {
        (mant | 0x0080_0000, (14 - e) as u32)
    };
    if shift > 24 {
        return sign;
    }
    let half = 1u32 << (shift - 1);
    let rest = m & ((1u32 << shift) - 1);
    let mut q = m >> shift;
    if rest > half || (rest == half && q & 1 == 1) {
        q += 1;
    }
    if e > 0 {
        let v = ((e as u32) << 10) + q;
        if v >= 0x7C00 {
            return sign | 0x7BFF;
        }
        sign | v as u16
    } else {
        sign | q as u16
    }
}

impl KvCache {
    /// Upper bound on cache positions, so a caller-supplied length can't ask for
    /// an unbounded allocation (1 Mi positions is far past Qwen2.5's 32k context).
    pub const MAX_POSITIONS: usize = 1 << 20;

    /// A new cache whose first `prefix.len` positions are `prefix` (shared, read-only) and that
    /// has room for `extra` positions of its own. Lossless: attention reads the same values in
    /// the same order as from a private copy, so logits are bit-identical.
    pub fn fork(prefix: &Arc<KvCache>, extra: usize) -> Result<KvCache, String> {
        Self::allocate(
            prefix.kv_dim,
            prefix.k.len(),
            prefix.format,
            extra,
            Some(Arc::clone(prefix)),
        )
    }

    fn allocate(
        kv_dim: usize,
        layers: usize,
        format: KvFormat,
        extra: usize,
        prefix: Option<Arc<Self>>,
    ) -> Result<Self, String> {
        let base = prefix.as_ref().map_or(0, |p| p.len);
        let max_len = base.checked_add(extra).ok_or("cache length overflow")?;
        if max_len > Self::MAX_POSITIONS {
            return Err(format!(
                "cache of {max_len} positions exceeds {}",
                Self::MAX_POSITIONS
            ));
        }
        let per_layer = kv_dim.checked_mul(extra).ok_or("cache size overflow")?;
        let width = if format == KvFormat::F32 { 4 } else { 2 };
        per_layer
            .checked_mul(width)
            .and_then(|bytes| bytes.checked_mul(layers))
            .and_then(|bytes| bytes.checked_mul(2))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or("cache size overflow")?;
        Ok(KvCache {
            k: (0..layers).map(|_| KvBuf::new(format, per_layer)).collect(),
            v: (0..layers).map(|_| KvBuf::new(format, per_layer)).collect(),
            format,
            prefix,
            kv_dim,
            base,
            max_len,
            len: base,
        })
    }

    /// Bytes of K and V stored in this cache, not counting a shared prefix.
    pub fn own_bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(KvBuf::bytes).sum()
    }

    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Calls `f(k, v, n)` for each stored run of positions `0..upto`, oldest first, where `k`
    /// and `v` hold `n` positions of layer `li` back to back.
    fn runs(
        &self,
        li: usize,
        upto: usize,
        kv_dim: usize,
        f: &mut impl FnMut(KvRun<'_>, KvRun<'_>, usize),
    ) {
        if let Some(p) = &self.prefix {
            p.runs(li, upto.min(self.base), kv_dim, f);
        }
        if upto > self.base {
            let n = upto - self.base;
            f(self.k[li].run(n * kv_dim), self.v[li].run(n * kv_dim), n);
        }
    }
}

fn meta_u(g: &GgufFile, key: &str) -> Result<usize, String> {
    g.metadata(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("missing metadata {key}"))
}

fn meta_f(g: &GgufFile, key: &str, default: f32) -> f32 {
    match g.metadata(key) {
        Some(GgufValue::F32(v)) => *v,
        Some(GgufValue::F64(v)) => *v as f32,
        _ => default,
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64;
    let inv = (1.0 / (ms + f64::from(eps)).sqrt()) as f32;
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * inv * g;
    }
}

impl Qwen2Model {
    /// Loads every tensor into RAM, checking shapes against the metadata.
    pub fn load<R: Read + Seek>(g: &GgufFile, r: &mut R, lim: &GgufLimits) -> Result<Self, String> {
        Self::load_impl(g, r, lim, None, true)
    }

    /// Like [`Self::load`], but a separate `output.weight` stays in the file. Only
    /// [`Self::forward_hidden`] works on the result; [`lean_head::LeanHead`] picks the token.
    pub fn load_without_head<R: Read + Seek>(
        g: &GgufFile,
        r: &mut R,
        lim: &GgufLimits,
    ) -> Result<Self, String> {
        Self::load_impl(g, r, lim, None, false)
    }

    /// Like [`Self::load`], but what `st` names stays in `src` (the same GGUF file `g` was
    /// parsed from) and is never read into RAM at load: the embedding is read one row per
    /// token, layer matrices one at a time by their matmul. Lossless: logits are bit-identical
    /// to [`Self::load`]. For models that don't fit in RAM, at the cost of file reads per token.
    pub fn load_streaming<R: Read + Seek + Send + 'static>(
        g: &GgufFile,
        src: R,
        lim: &GgufLimits,
        st: Streaming,
    ) -> Result<Self, String> {
        let shared: SharedSource = Arc::new(Mutex::new(Box::new(src)));
        let mut guard = shared.lock().map_err(|_| "reader poisoned".to_string())?;
        Self::load_impl(g, &mut *guard, lim, Some((&shared, st)), true)
    }

    fn load_impl<R: Read + Seek>(
        g: &GgufFile,
        r: &mut R,
        lim: &GgufLimits,
        disk: Option<(&SharedSource, Streaming)>,
        keep_head: bool,
    ) -> Result<Self, String> {
        let arch = g
            .metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        if arch != "qwen2" {
            return Err(format!("architecture `{arch}` is not qwen2"));
        }
        let n_layer = meta_u(g, "qwen2.block_count")?;
        let dim = meta_u(g, "qwen2.embedding_length")?;
        let ffn_dim = meta_u(g, "qwen2.feed_forward_length")?;
        let n_head = meta_u(g, "qwen2.attention.head_count")?;
        let n_kv_head = meta_u(g, "qwen2.attention.head_count_kv").unwrap_or(n_head);
        if n_head == 0
            || n_kv_head == 0
            || dim % n_head != 0
            || n_head % n_kv_head != 0
            || dim % 32 != 0
            || ffn_dim % 32 != 0
        {
            return Err("inconsistent attention or block sizes".into());
        }
        let head_dim = dim / n_head;
        if head_dim % 2 != 0 {
            return Err("head size must be even for RoPE".into());
        }
        let tensor = |name: &str| {
            g.tensor(name)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let mut r = r;
        let mut mat = |name: &str, rows: usize, cols: usize| -> Result<Matrix, String> {
            let m = Matrix::load(g, &mut r, tensor(name)?, lim)?;
            if m.rows() != rows || m.cols() != cols {
                return Err(format!(
                    "{name}: shape {}x{} != {rows}x{cols}",
                    m.rows(),
                    m.cols()
                ));
            }
            Ok(m)
        };
        let embd_t = tensor("token_embd.weight")?;
        let vocab = usize::try_from(*embd_t.dims.get(1).ok_or("token_embd is not 2-D")?)
            .map_err(|e| e.to_string())?;
        let embd = match disk {
            Some((src, st)) if st.embedding => {
                if !st.head && g.tensor("output.weight").is_none() {
                    return Err("the LM head is tied to the embedding; it must stay in RAM".into());
                }
                let d = disk_matrix(g, src, "token_embd.weight", vocab, dim)?;
                Embedding::OnDisk {
                    src: d.src,
                    start: d.start,
                    ty: d.ty,
                    rows: vocab,
                    cols: dim,
                    row_bytes: d.bytes / vocab.max(1),
                }
            }
            _ => Embedding::Resident(mat("token_embd.weight", vocab, dim)?),
        };
        let layer_src = match disk {
            Some((src, st)) if st.layers => Some(src),
            _ => None,
        };
        macro_rules! weight {
            ($name:expr, $rows:expr, $cols:expr) => {
                match layer_src {
                    Some(src) => Weight::OnDisk(disk_matrix(g, src, &$name, $rows, $cols)?),
                    None => Weight::Resident(mat(&$name, $rows, $cols)?),
                }
            };
        }
        let kv_dim = n_kv_head * head_dim;
        // Every layer has its own tensors, so a larger count is a lie: refuse it before reserving.
        if n_layer > g.tensors.len() {
            return Err(format!(
                "{n_layer} layers but only {} tensors",
                g.tensors.len()
            ));
        }
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}");
            layers.push(Layer {
                attn_norm: Vec::new(),
                wq: weight!(format!("{p}.attn_q.weight"), dim, dim),
                wk: weight!(format!("{p}.attn_k.weight"), kv_dim, dim),
                wv: weight!(format!("{p}.attn_v.weight"), kv_dim, dim),
                bq: Vec::new(),
                bk: Vec::new(),
                bv: Vec::new(),
                wo: weight!(format!("{p}.attn_output.weight"), dim, dim),
                ffn_norm: Vec::new(),
                w_gate: weight!(format!("{p}.ffn_gate.weight"), ffn_dim, dim),
                w_up: weight!(format!("{p}.ffn_up.weight"), ffn_dim, dim),
                w_down: weight!(format!("{p}.ffn_down.weight"), dim, ffn_dim),
            });
        }
        let has_head = g.tensor("output.weight").is_some();
        let output = match disk {
            _ if !keep_head => None,
            Some((src, st)) if st.head => {
                let name = if has_head {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                Some(Weight::OnDisk(disk_matrix(g, src, name, vocab, dim)?))
            }
            _ if has_head => Some(Weight::Resident(mat("output.weight", vocab, dim)?)),
            _ => None,
        };
        let mut vecf = |name: &str, len: usize, required: bool| -> Result<Vec<f32>, String> {
            match g.tensor(name) {
                Some(t) => {
                    let v = g
                        .read_f32(&mut r, t, lim)
                        .map_err(|e| format!("{name}: {e}"))?;
                    if v.len() != len {
                        return Err(format!("{name}: length {} != {len}", v.len()));
                    }
                    Ok(v)
                }
                None if !required => Ok(vec![0.0; len]),
                None => Err(format!("missing tensor {name}")),
            }
        };
        for (i, l) in layers.iter_mut().enumerate() {
            let p = format!("blk.{i}");
            l.attn_norm = vecf(&format!("{p}.attn_norm.weight"), dim, true)?;
            l.ffn_norm = vecf(&format!("{p}.ffn_norm.weight"), dim, true)?;
            l.bq = vecf(&format!("{p}.attn_q.bias"), dim, false)?;
            l.bk = vecf(&format!("{p}.attn_k.bias"), kv_dim, false)?;
            l.bv = vecf(&format!("{p}.attn_v.bias"), kv_dim, false)?;
        }
        let out_norm = vecf("output_norm.weight", dim, true)?;
        let cfg = Qwen2Config {
            n_layer,
            dim,
            ffn_dim,
            n_head,
            n_kv_head,
            head_dim,
            vocab,
            rope_base: meta_f(g, "qwen2.rope.freq_base", 10_000.0),
            rms_eps: meta_f(g, "qwen2.attention.layer_norm_rms_epsilon", 1e-6),
        };
        Ok(Self {
            cfg,
            embd,
            layers,
            out_norm,
            output,
            head_evicted: has_head && !keep_head,
        })
    }

    /// Runs `pass` with a [`Feed`] over the layer matrices. When some of them stay in the file, a
    /// second thread reads the next ones while the current matmul runs. Same bytes, same decode,
    /// same order, so results are bit-identical. At most three matrices are in RAM at once: the
    /// one in use, one waiting and one just read.
    fn with_feed<'s, R>(&'s self, pass: impl FnOnce(&Feed<'s>) -> R) -> R {
        let streamed = self
            .layers
            .iter()
            .flat_map(Layer::in_order)
            .any(|w| matches!(w, Weight::OnDisk(_)));
        if !streamed {
            return pass(&Feed::Direct);
        }
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::sync_channel(1);
            s.spawn(move || {
                for w in self.layers.iter().flat_map(Layer::in_order) {
                    // The pass stopped early (an error): nothing else to read.
                    if tx.send((w, w.get())).is_err() {
                        return;
                    }
                }
            });
            // Owned here, so the reader is released before the scope waits for it.
            let feed = Feed::Ahead(rx);
            pass(&feed)
        })
    }

    /// Adds the q/k/v biases, applies RoPE at `pos` and stores k and v in the cache.
    fn qkv_post(
        &self,
        li: usize,
        pos: usize,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        cache: &mut KvCache,
    ) {
        let c = &self.cfg;
        let l = &self.layers[li];
        let kv_dim = c.n_kv_head * c.head_dim;
        for (a, b) in q.iter_mut().zip(&l.bq) {
            *a += b;
        }
        for (a, b) in k.iter_mut().zip(&l.bk) {
            *a += b;
        }
        for (a, b) in v.iter_mut().zip(&l.bv) {
            *a += b;
        }
        self.rope(q, c.n_head, pos);
        self.rope(k, c.n_kv_head, pos);
        let at = pos - cache.base;
        cache.k[li].write(at * kv_dim, k);
        cache.v[li].write(at * kv_dim, v);
    }

    /// Causal grouped-query attention of query `q` at `pos` over cache positions `0..=pos`.
    fn attend(
        &self,
        li: usize,
        pos: usize,
        q: &[f32],
        cache: &KvCache,
        scores: &mut [f32],
        att: &mut [f32],
    ) {
        let c = &self.cfg;
        let kv_dim = c.n_kv_head * c.head_dim;
        let group = c.n_head / c.n_kv_head;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let scores = &mut scores[..=pos];
        let hd = c.head_dim;
        let mut tmp = vec![0.0f32; hd];
        for hh in 0..c.n_head {
            let kvh = hh / group;
            let qh = &q[hh * hd..(hh + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            let mut t = 0;
            cache.runs(li, pos + 1, kv_dim, &mut |ks, _, n| {
                for j in 0..n {
                    let kt = ks.slice(j * kv_dim + kvh * hd, hd, &mut tmp);
                    let s = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[t] = s;
                    max = max.max(s);
                    t += 1;
                }
            });
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let out = &mut att[hh * hd..(hh + 1) * hd];
            out.fill(0.0);
            let mut t = 0;
            cache.runs(li, pos + 1, kv_dim, &mut |_, vs, n| {
                for j in 0..n {
                    let p = scores[t] / sum;
                    let vt = vs.slice(j * kv_dim + kvh * hd, hd, &mut tmp);
                    for (a, b) in out.iter_mut().zip(vt) {
                        *a += p * b;
                    }
                    t += 1;
                }
            });
        }
    }

    /// Runs `tokens` at the cache's next positions as one batch and returns the logits of the
    /// last one. Each weight row is read once for the whole batch instead of once per token,
    /// and the LM head runs only for the last position. Bit-exact with [`Self::forward`] per
    /// token: the per-row arithmetic is the same code.
    pub fn prefill<'s>(
        &'s self,
        tokens: &[usize],
        cache: &mut KvCache,
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("empty batch".into());
        }
        if cache.len + tokens.len() > cache.max_len {
            return Err("KV cache is full".into());
        }
        let pos0 = cache.len;
        let slots: Vec<(usize, usize)> = (0..tokens.len()).map(|p| (0, pos0 + p)).collect();
        let mut out = self.batch_impl(
            tokens,
            &mut [cache],
            &slots,
            &[tokens.len() - 1],
            path,
            pool,
        )?;
        cache.len += tokens.len();
        Ok(out.pop().unwrap_or_default())
    }

    /// One decode step for several sequences at once: `tokens[i]` goes at the next position of
    /// `caches[i]`, and the logits of every sequence come back in order. Each weight row (the
    /// head included) is read once per step for all of them instead of once per sequence, the
    /// same way [`Self::prefill`] batches a prompt. Bit-exact with [`Self::forward`] on each
    /// sequence alone.
    pub fn decode_batch<'s>(
        &'s self,
        tokens: &[usize],
        caches: &mut [&mut KvCache],
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() || tokens.len() != caches.len() {
            return Err("one token per cache is needed".into());
        }
        if caches.iter().any(|c| c.len >= c.max_len) {
            return Err("KV cache is full".into());
        }
        let slots: Vec<(usize, usize)> =
            caches.iter().enumerate().map(|(i, c)| (i, c.len)).collect();
        let heads: Vec<usize> = (0..tokens.len()).collect();
        let out = self.batch_impl(tokens, caches, &slots, &heads, path, pool)?;
        for c in caches.iter_mut() {
            c.len += 1;
        }
        Ok(out)
    }

    /// The batched pass of [`Self::prefill`], returning the head input of **every** position
    /// (`tokens.len() × dim`). To drop the last `d` positions, as after a rejected draft, lower
    /// `cache.len` by `d`.
    pub fn hidden_batch<'s>(
        &'s self,
        tokens: &[usize],
        cache: &mut KvCache,
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("empty batch".into());
        }
        if cache.len + tokens.len() > cache.max_len {
            return Err("KV cache is full".into());
        }
        let pos0 = cache.len;
        let slots: Vec<(usize, usize)> = (0..tokens.len()).map(|p| (0, pos0 + p)).collect();
        let mut x = self.layers_batch(tokens, &mut [cache], &slots, path, pool)?;
        for row in x.chunks_mut(self.cfg.dim) {
            let raw = row.to_vec();
            rmsnorm(&raw, &self.out_norm, self.cfg.rms_eps, row);
        }
        cache.len += tokens.len();
        Ok(x)
    }

    /// Runs `tokens` as one batch: token `p` goes to `caches[slots[p].0]` at position
    /// `slots[p].1`, and the logits of the rows in `heads` are returned. Callers check capacity
    /// and advance `len`.
    fn batch_impl<'s>(
        &'s self,
        tokens: &[usize],
        caches: &mut [&mut KvCache],
        slots: &[(usize, usize)],
        heads: &[usize],
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if self.head_evicted {
            return Err("the LM head is not in RAM; use lean_head".into());
        }
        if heads.iter().any(|h| *h >= tokens.len()) {
            return Err("empty or inconsistent batch".into());
        }
        let x = self.layers_batch(tokens, caches, slots, path, pool)?;
        let c = &self.cfg;
        let dim = c.dim;
        let quant = |x: &[f32]| match path {
            Path::Optimized(_) | Path::Mixed(_) => Some(quantize_row_q8_0(x)),
            Path::Reference => None,
        };
        let nh = heads.len();
        let mut xl = vec![0.0f32; nh * dim];
        for (j, &p) in heads.iter().enumerate() {
            rmsnorm(
                &x[p * dim..(p + 1) * dim],
                &self.out_norm,
                c.rms_eps,
                &mut xl[j * dim..(j + 1) * dim],
            );
        }
        let mut logits = vec![0.0f32; nh * c.vocab];
        self.head_matmul(&xl, quant(&xl).as_deref(), nh, path, pool, &mut logits)?;
        Ok(logits.chunks(c.vocab).map(<[f32]>::to_vec).collect())
    }

    /// Every layer of a batch: the last hidden state of each token, before the output norm.
    fn layers_batch<'s>(
        &'s self,
        tokens: &[usize],
        caches: &mut [&mut KvCache],
        slots: &[(usize, usize)],
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let n = tokens.len();
        if n == 0 || slots.len() != n {
            return Err("empty or inconsistent batch".into());
        }
        if let Some(t) = tokens.iter().find(|t| **t >= c.vocab) {
            return Err(format!("token {t} is outside the vocabulary"));
        }
        if slots
            .iter()
            .any(|(ci, pos)| *ci >= caches.len() || *pos >= caches[*ci].max_len)
        {
            return Err("batch slot outside its cache".into());
        }
        let mm = |m: MatRef<'s>,
                  xs: &[f32],
                  xq: Option<&[Q8Block]>,
                  rows_in: usize,
                  p: Path<'s>,
                  out: &mut [f32]| {
            match pool {
                Some(pl) => pl.matmul_ref(m, xs, xq, rows_in, p, out),
                None => m.get().matmul(xs, xq, rows_in, p, out),
            }
        };
        let quant = |x: &[f32]| match path {
            Path::Optimized(_) | Path::Mixed(_) => Some(quantize_row_q8_0(x)),
            Path::Reference => None,
        };
        let (dim, kv_dim, ffn) = (c.dim, c.n_kv_head * c.head_dim, c.ffn_dim);
        let mut x = vec![0.0f32; n * dim];
        for (p, t) in tokens.iter().enumerate() {
            self.embd.row(*t, &mut x[p * dim..(p + 1) * dim])?;
        }
        let mut h = vec![0.0f32; n * dim];
        let mut q = vec![0.0f32; n * dim];
        let mut k = vec![0.0f32; n * kv_dim];
        let mut v = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * dim];
        let mut o = vec![0.0f32; n * dim];
        let mut gate = vec![0.0f32; n * ffn];
        let mut up = vec![0.0f32; n * ffn];
        let mut scores = vec![0.0f32; slots.iter().map(|s| s.1 + 1).max().unwrap_or(1)];
        self.with_feed(|feed| -> Result<(), String> {
            for (li, l) in self.layers.iter().enumerate() {
                for p in 0..n {
                    rmsnorm(
                        &x[p * dim..(p + 1) * dim],
                        &l.attn_norm,
                        c.rms_eps,
                        &mut h[p * dim..(p + 1) * dim],
                    );
                }
                let hq = quant(&h);
                mm(feed.get(&l.wq)?, &h, hq.as_deref(), n, path, &mut q);
                mm(feed.get(&l.wk)?, &h, hq.as_deref(), n, path, &mut k);
                mm(feed.get(&l.wv)?, &h, hq.as_deref(), n, path, &mut v);
                for (p, &(ci, pos)) in slots.iter().enumerate() {
                    self.qkv_post(
                        li,
                        pos,
                        &mut q[p * dim..(p + 1) * dim],
                        &mut k[p * kv_dim..(p + 1) * kv_dim],
                        &mut v[p * kv_dim..(p + 1) * kv_dim],
                        caches[ci],
                    );
                }
                for (p, &(ci, pos)) in slots.iter().enumerate() {
                    self.attend(
                        li,
                        pos,
                        &q[p * dim..(p + 1) * dim],
                        caches[ci],
                        &mut scores,
                        &mut att[p * dim..(p + 1) * dim],
                    );
                }
                match path {
                    Path::Mixed(_) => mm(feed.get(&l.wo)?, &att, None, n, Path::Reference, &mut o),
                    _ => mm(
                        feed.get(&l.wo)?,
                        &att,
                        quant(&att).as_deref(),
                        n,
                        path,
                        &mut o,
                    ),
                }
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
                for p in 0..n {
                    rmsnorm(
                        &x[p * dim..(p + 1) * dim],
                        &l.ffn_norm,
                        c.rms_eps,
                        &mut h[p * dim..(p + 1) * dim],
                    );
                }
                let hq = quant(&h);
                mm(feed.get(&l.w_gate)?, &h, hq.as_deref(), n, path, &mut gate);
                mm(feed.get(&l.w_up)?, &h, hq.as_deref(), n, path, &mut up);
                for (g, u) in gate.iter_mut().zip(&up) {
                    *g = *g / (1.0 + (-*g).exp()) * u;
                }
                mm(
                    feed.get(&l.w_down)?,
                    &gate,
                    quant(&gate).as_deref(),
                    n,
                    path,
                    &mut o,
                );
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
            }
            Ok(())
        })?;
        Ok(x)
    }

    /// Weight bytes held in RAM.
    pub fn resident_bytes(&self) -> usize {
        let mut n = self.embd.resident_bytes() + self.out_norm.len() * 4;
        n += self.output.as_ref().map_or(0, Weight::resident_bytes);
        for l in &self.layers {
            n += [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down]
                .iter()
                .map(|w| w.resident_bytes())
                .sum::<usize>();
            n += (l.attn_norm.len() + l.ffn_norm.len() + l.bq.len() + l.bk.len() + l.bv.len()) * 4;
        }
        n
    }

    /// The LM head when it is in RAM: `output.weight`, or the embedding when they are tied.
    fn resident_head(&self) -> Option<&Matrix> {
        if self.head_evicted {
            return None;
        }
        match (&self.output, &self.embd) {
            (Some(Weight::Resident(m)), _) | (None, Embedding::Resident(m)) => Some(m),
            _ => None,
        }
    }

    /// Rows of the head read per block when it stays in the file (3.3 MiB for Qwen2.5-0.5B's
    /// Q8_0 head). Small in tests so the tiny model's 96-row head spans several blocks.
    #[cfg(not(test))]
    const HEAD_BLOCK_ROWS: usize = 4096;
    #[cfg(test)]
    const HEAD_BLOCK_ROWS: usize = 40;

    /// `out[p * vocab + r] = head[r] · xs[p]` for `n` inputs. A head left in the file is read
    /// `HEAD_BLOCK_ROWS` rows at a time, so only one block is ever in RAM; each row's dot is the
    /// same code either way, so the logits are bit-identical.
    fn head_matmul<'s>(
        &'s self,
        xs: &[f32],
        xq: Option<&[Q8Block]>,
        n: usize,
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let run = |m: MatRef<'s>, out: &mut [f32]| match pool {
            Some(pl) => pl.matmul_ref(m, xs, xq, n, path, out),
            None => m.get().matmul(xs, xq, n, path, out),
        };
        if let Some(m) = self.resident_head() {
            run(MatRef::Borrowed(m), out);
            return Ok(());
        }
        let Some(Weight::OnDisk(d)) = &self.output else {
            return Err("the LM head is tied to an embedding that is not in RAM".into());
        };
        // The next block is read while the current one is multiplied, as in [`Self::with_feed`].
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::sync_channel(1);
            s.spawn(move || {
                for r0 in (0..d.rows).step_by(Self::HEAD_BLOCK_ROWS) {
                    let r1 = (r0 + Self::HEAD_BLOCK_ROWS).min(d.rows);
                    if tx.send((r0, r1, d.read_rows(r0, r1))).is_err() {
                        return;
                    }
                }
            });
            let mut part = Vec::new();
            let mut done = 0;
            for (r0, r1, block) in rx {
                part.resize(n * (r1 - r0), 0.0);
                run(MatRef::Shared(Arc::new(block?)), &mut part);
                for p in 0..n {
                    out[p * d.rows + r0..p * d.rows + r1]
                        .copy_from_slice(&part[p * (r1 - r0)..(p + 1) * (r1 - r0)]);
                }
                done = r1;
            }
            if done == d.rows {
                Ok(())
            } else {
                Err("the weight reader stopped".into())
            }
        })
    }

    /// [`Matrix::pack`] for every matrix in RAM. Worth it with a kernel that has its own
    /// [`crate::ComputeBackend::q4_0_packed_rows`]; the others undo it row by row, which is slow.
    pub fn pack(&mut self) {
        if let Embedding::Resident(m) = &mut self.embd {
            m.pack();
        }
        let layers = self.layers.iter_mut().flat_map(|l| {
            [
                &mut l.wq,
                &mut l.wk,
                &mut l.wv,
                &mut l.wo,
                &mut l.w_gate,
                &mut l.w_up,
                &mut l.w_down,
            ]
        });
        for w in layers.chain(&mut self.output) {
            if let Weight::Resident(m) = w {
                m.pack();
            }
        }
    }

    /// Whether the token embedding is read from the file per token.
    pub fn embedding_on_disk(&self) -> bool {
        matches!(self.embd, Embedding::OnDisk { .. })
    }

    /// Moves the token embedding out of RAM: from now on each token reads its one row from
    /// `src` (the same GGUF file `g` was parsed from). Lossless: rows decode with the same code,
    /// so logits are bit-identical. Refused when the LM head is tied to the embedding, because
    /// the head reads every row on every token. Returns the bytes freed.
    pub fn stream_embedding<R: Read + Seek + Send + 'static>(
        &mut self,
        g: &GgufFile,
        src: R,
    ) -> Result<usize, String> {
        if self.output.is_none() && !self.head_evicted {
            return Err("the LM head is tied to the embedding; it must stay in RAM".into());
        }
        let Embedding::Resident(m) = &self.embd else {
            return Ok(0);
        };
        let (rows, cols) = (m.rows(), m.cols());
        let src: SharedSource = Arc::new(Mutex::new(Box::new(src)));
        let d = disk_matrix(g, &src, "token_embd.weight", rows, cols)?;
        let freed = m.resident_bytes();
        self.embd = Embedding::OnDisk {
            src,
            start: d.start,
            ty: d.ty,
            rows,
            cols,
            row_bytes: d.bytes / rows.max(1),
        };
        Ok(freed)
    }

    /// Moves every layer matrix (q, k, v, output, gate, up, down) out of RAM: each matmul reads
    /// its one tensor from `src` (the same GGUF file `g` was parsed from) and frees it after.
    /// Lossless: logits are bit-identical. All shapes are checked before anything moves.
    /// Returns the bytes freed. To never hold them at all, use [`Self::load_streaming`].
    pub fn stream_weights<R: Read + Seek + Send + 'static>(
        &mut self,
        g: &GgufFile,
        src: R,
    ) -> Result<usize, String> {
        let src: SharedSource = Arc::new(Mutex::new(Box::new(src)));
        let mut planned = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            for (site, w) in Self::layer_weights(l) {
                if let Weight::Resident(m) = w {
                    let name = format!("blk.{li}.{site}.weight");
                    planned.push(Some(disk_matrix(g, &src, &name, m.rows(), m.cols())?));
                } else {
                    planned.push(None);
                }
            }
        }
        let mut freed = 0usize;
        let mut planned = planned.into_iter();
        for l in &mut self.layers {
            for w in [
                &mut l.wq,
                &mut l.wk,
                &mut l.wv,
                &mut l.wo,
                &mut l.w_gate,
                &mut l.w_up,
                &mut l.w_down,
            ] {
                if let Some(Some(d)) = planned.next() {
                    freed += w.resident_bytes();
                    *w = Weight::OnDisk(d);
                }
            }
        }
        Ok(freed)
    }

    /// A layer's seven matrices with their GGUF site names, in a fixed order.
    fn layer_weights(l: &Layer) -> [(&'static str, &Weight); 7] {
        [
            ("attn_q", &l.wq),
            ("attn_k", &l.wk),
            ("attn_v", &l.wv),
            ("attn_output", &l.wo),
            ("ffn_gate", &l.w_gate),
            ("ffn_up", &l.w_up),
            ("ffn_down", &l.w_down),
        ]
    }

    /// Reserve up to [`KvCache::MAX_POSITIONS`] positions with checked buffer sizes.
    pub fn new_cache(&self, max_len: usize) -> Result<KvCache, String> {
        self.new_cache_with(max_len, KvFormat::F32)
    }

    /// A cache that stores K and V as `format` ([`KvFormat::F16`] is lossy).
    pub fn new_cache_with(&self, max_len: usize, format: KvFormat) -> Result<KvCache, String> {
        let kv_dim = self
            .cfg
            .n_kv_head
            .checked_mul(self.cfg.head_dim)
            .ok_or("KV dimension overflow")?;
        KvCache::allocate(kv_dim, self.cfg.n_layer, format, max_len, None)
    }

    fn rope(&self, v: &mut [f32], n_heads: usize, pos: usize) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        // The angles depend only on the position and the pair, so they are computed once per
        // call instead of once per head (same formula, so the same values bit for bit).
        let angles: Vec<(f64, f64)> = (0..half)
            .map(|i| {
                let freq = f64::from(self.cfg.rope_base).powf(-2.0 * i as f64 / hd as f64);
                (pos as f64 * freq).sin_cos()
            })
            .collect();
        for h in 0..n_heads {
            let x = &mut v[h * hd..(h + 1) * hd];
            for (i, &(sin, cos)) in angles.iter().enumerate() {
                let (a, b) = (f64::from(x[i]), f64::from(x[i + half]));
                x[i] = (a * cos - b * sin) as f32;
                x[i + half] = (a * sin + b * cos) as f32;
            }
        }
    }

    /// Runs one token at the cache's next position and returns the logits.
    pub fn forward(
        &self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'_>,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(token, cache, path, None, None)
    }

    /// Runs one token and returns the normalized hidden state that feeds the LM head, without
    /// computing any logit. `observe(layer, site, x)` sees, and may change, the input of the four
    /// activation sites (0 attention q/k/v, 1 attn_output, 2 ffn_gate/ffn_up, 3 ffn_down) and the
    /// residual stream after each layer (4).
    pub fn forward_hidden<'s>(
        &'s self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
        observe: Option<&mut Observer<'_>>,
    ) -> Result<Vec<f32>, String> {
        let x = self.hidden_impl(token, cache, path, &mut None, pool, observe)?;
        cache.len += 1;
        Ok(x)
    }

    /// [`Self::forward`] with matmul rows split over a persistent [`Pool`] instead of threads
    /// spawned per matmul.
    pub fn forward_pooled<'s>(
        &'s self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'s>,
        pool: &Pool<'s>,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(token, cache, path, None, Some(pool))
    }

    /// Like [`Self::forward`], and also records the residual stream after every attention and
    /// FFN block and the quantization error of every matmul site into `probe` (diagnostics only:
    /// each site is computed twice more).
    pub fn forward_probed(
        &self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'_>,
        probe: &mut Probe<'_>,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(token, cache, path, Some(probe), None)
    }

    fn probe_site(m: &Matrix, x: &[f32], site: usize, probe: &mut Probe<'_>) {
        let mut opt = vec![0.0f32; m.rows()];
        let mut reference = vec![0.0f32; m.rows()];
        m.matvec(x, None, Path::Optimized(probe.backend), &mut opt);
        m.matvec(x, None, Path::Reference, &mut reference);
        for (a, b) in opt.iter().zip(&reference) {
            probe.site_err2[site] += (f64::from(*a) - f64::from(*b)).powi(2);
            probe.site_ref2[site] += f64::from(*b).powi(2);
        }
    }

    fn forward_impl<'s>(
        &'s self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'s>,
        mut probe: Option<&mut Probe<'_>>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<f32>, String> {
        if self.head_evicted {
            return Err("the LM head is not in RAM; use lean_head".into());
        }
        let x = self.hidden_impl(token, cache, path, &mut probe, pool, None)?;
        let logits = self.head_logits(&x, path, pool)?;
        if let Some(p) = probe {
            let whole;
            let head = match (self.resident_head(), &self.output) {
                (Some(m), _) => m,
                (None, Some(Weight::OnDisk(d))) => {
                    whole = d.read()?;
                    &whole
                }
                _ => return Err("the LM head is not readable".into()),
            };
            Self::probe_site(head, &x, 7, p);
        }
        cache.len += 1;
        Ok(logits)
    }

    /// The token embedding table, when it is in RAM.
    pub fn embedding(&self) -> Option<&Matrix> {
        match &self.embd {
            Embedding::Resident(m) => Some(m),
            Embedding::OnDisk { .. } => None,
        }
    }

    /// Every logit for a hidden state of [`Self::forward_hidden`].
    pub fn head_logits<'s>(
        &'s self,
        x: &[f32],
        path: Path<'s>,
        pool: Option<&Pool<'s>>,
    ) -> Result<Vec<f32>, String> {
        if self.head_evicted {
            return Err("the LM head is not in RAM; use lean_head".into());
        }
        if x.len() != self.cfg.dim {
            return Err("wrong hidden size".into());
        }
        let xq = match path {
            Path::Optimized(_) | Path::Mixed(_) => Some(quantize_row_q8_0(x)),
            Path::Reference => None,
        };
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.head_matmul(x, xq.as_deref(), 1, path, pool, &mut logits)?;
        Ok(logits)
    }

    fn hidden_impl<'s>(
        &'s self,
        token: usize,
        cache: &mut KvCache,
        path: Path<'s>,
        probe: &mut Option<&mut Probe<'_>>,
        pool: Option<&Pool<'s>>,
        mut observe: Option<&mut Observer<'_>>,
    ) -> Result<Vec<f32>, String> {
        let mv =
            |m: MatRef<'s>, x: &[f32], xq: Option<&[Q8Block]>, p: Path<'s>, out: &mut [f32]| {
                match pool {
                    Some(pl) => pl.matmul_ref(m, x, xq, 1, p, out),
                    None => m.get().matvec(x, xq, p, out),
                }
            };
        let c = &self.cfg;
        if token >= c.vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        if cache.len >= cache.max_len {
            return Err("KV cache is full".into());
        }
        let pos = cache.len;
        let kv_dim = c.n_kv_head * c.head_dim;
        let mut x = vec![0.0f32; c.dim];
        self.embd.row(token, &mut x)?;
        let mut h = vec![0.0f32; c.dim];
        let mut q = vec![0.0f32; c.dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut att = vec![0.0f32; c.dim];
        let mut o = vec![0.0f32; c.dim];
        let mut gate = vec![0.0f32; c.ffn_dim];
        let mut up = vec![0.0f32; c.ffn_dim];
        let mut scores = vec![0.0f32; pos + 1];
        let quant = |x: &[f32]| match path {
            Path::Optimized(_) | Path::Mixed(_) => Some(quantize_row_q8_0(x)),
            Path::Reference => None,
        };
        self.with_feed(|feed| -> Result<(), String> {
            for (li, l) in self.layers.iter().enumerate() {
                rmsnorm(&x, &l.attn_norm, c.rms_eps, &mut h);
                if let Some(f) = observe.as_deref_mut() {
                    f(li, 0, &mut h);
                }
                let hq = quant(&h);
                mv(feed.get(&l.wq)?, &h, hq.as_deref(), path, &mut q);
                mv(feed.get(&l.wk)?, &h, hq.as_deref(), path, &mut k);
                mv(feed.get(&l.wv)?, &h, hq.as_deref(), path, &mut v);
                if let Some(p) = probe.as_deref_mut() {
                    Self::probe_site(l.wq.get()?.get(), &h, 0, p);
                    Self::probe_site(l.wk.get()?.get(), &h, 1, p);
                    Self::probe_site(l.wv.get()?.get(), &h, 2, p);
                }
                self.qkv_post(li, pos, &mut q, &mut k, &mut v, cache);
                self.attend(li, pos, &q, cache, &mut scores, &mut att);
                if let Some(f) = observe.as_deref_mut() {
                    f(li, 1, &mut att);
                }
                match path {
                    Path::Mixed(_) => mv(feed.get(&l.wo)?, &att, None, Path::Reference, &mut o),
                    _ => mv(feed.get(&l.wo)?, &att, quant(&att).as_deref(), path, &mut o),
                }
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
                if let Some(p) = probe.as_deref_mut() {
                    Self::probe_site(l.wo.get()?.get(), &att, 3, p);
                    p.residuals.push(x.clone());
                }
                rmsnorm(&x, &l.ffn_norm, c.rms_eps, &mut h);
                if let Some(f) = observe.as_deref_mut() {
                    f(li, 2, &mut h);
                }
                let hq = quant(&h);
                mv(feed.get(&l.w_gate)?, &h, hq.as_deref(), path, &mut gate);
                mv(feed.get(&l.w_up)?, &h, hq.as_deref(), path, &mut up);
                if let Some(p) = probe.as_deref_mut() {
                    Self::probe_site(l.w_gate.get()?.get(), &h, 4, p);
                    Self::probe_site(l.w_up.get()?.get(), &h, 5, p);
                }
                for (g, u) in gate.iter_mut().zip(&up) {
                    *g = *g / (1.0 + (-*g).exp()) * u;
                }
                if let Some(f) = observe.as_deref_mut() {
                    f(li, 3, &mut gate);
                }
                mv(
                    feed.get(&l.w_down)?,
                    &gate,
                    quant(&gate).as_deref(),
                    path,
                    &mut o,
                );
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
                if let Some(p) = probe.as_deref_mut() {
                    Self::probe_site(l.w_down.get()?.get(), &gate, 6, p);
                    p.residuals.push(x.clone());
                }
                if let Some(f) = observe.as_deref_mut() {
                    f(li, 4, &mut x);
                }
            }
            Ok(())
        })?;
        rmsnorm(&x.clone(), &self.out_norm, c.rms_eps, &mut x);
        Ok(x)
    }
}

/// Callback of [`Qwen2Model::forward_hidden`]: `(layer, site, values)`.
pub type Observer<'a> = dyn FnMut(usize, usize, &mut [f32]) + 'a;

/// Matmul sites recorded by [`Probe`], in order.
pub const PROBE_SITES: [&str; 8] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "output",
];

/// Diagnostics collected by [`Qwen2Model::forward_probed`].
pub struct Probe<'a> {
    /// Backend for the optimized side of each site comparison.
    pub backend: &'a dyn ComputeBackend,
    /// Residual stream after each attention block and each FFN block, in order, per position.
    pub residuals: Vec<Vec<f32>>,
    /// Sum of squared (optimized − reference) outputs per site, on the same input.
    pub site_err2: [f64; 8],
    /// Sum of squared reference outputs per site.
    pub site_ref2: [f64; 8],
}

impl<'a> Probe<'a> {
    pub fn new(backend: &'a dyn ComputeBackend) -> Self {
        Self {
            backend,
            residuals: Vec::new(),
            site_err2: [0.0; 8],
            site_ref2: [0.0; 8],
        }
    }
}

/// Index of the largest logit (first on ties).
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// `-log softmax(logits)[target]`, computed in `f64`.
pub fn nll(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let sum: f64 = logits
        .iter()
        .map(|v| (f64::from(*v) - f64::from(max)).exp())
        .sum();
    sum.ln() + f64::from(max) - f64::from(logits[target])
}

/// GPT-2 byte ↔ unicode table used by byte-level BPE.
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        let keep =
            (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        table[b as usize] = if keep {
            char::from(b)
        } else {
            let c = char::from_u32(256 + n).unwrap_or('\u{FFFD}');
            n += 1;
            c
        };
    }
    table
}

/// Byte-level BPE tokenizer read from `tokenizer.ggml.*` metadata.
pub struct Tokenizer {
    /// Every token's text back to back; token `i` is `text[offs[i]..offs[i + 1]]`.
    text: String,
    offs: Vec<u32>,
    /// The id of each byte's one-character token (`u32::MAX` if the vocabulary lacks it).
    byte_id: [u32; 256],
    /// `(left id, right id) -> (merge rank, merged id)`, for merges whose pieces and result are
    /// all tokens. BPE then runs on ids, with no string per pair (a few MiB instead of tens).
    merges: HashMap<(u32, u32), (u32, u32)>,
    from_char: HashMap<char, u8>,
}

/// Qwen2 pre-tokenizer, following its regex alternative by alternative:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
fn pre_tokenize(text: &str) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];
    let ch: Vec<char> = text.chars().collect();
    let n = ch.len();
    let letter = letters::is_letter;
    let digit = |c: char| c.is_numeric();
    let newline = |c: char| c == '\n' || c == '\r';
    let space = |c: char| c.is_whitespace();
    let other = |c: char| !space(c) && !letter(c) && !digit(c);
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = ch[i];
        let contraction = if c == '\'' {
            CONTRACTIONS.iter().find_map(|suf| {
                let k = suf.chars().count();
                let hit = i + 1 + k <= n
                    && ch[i + 1..i + 1 + k]
                        .iter()
                        .zip(suf.chars())
                        .all(|(a, b)| a.to_lowercase().eq(b.to_lowercase()));
                hit.then_some(k)
            })
        } else {
            None
        };
        if let Some(k) = contraction {
            i += 1 + k;
        } else if letter(c) || (!newline(c) && !digit(c) && i + 1 < n && letter(ch[i + 1])) {
            i += 1;
            while i < n && letter(ch[i]) {
                i += 1;
            }
        } else if digit(c) {
            i += 1;
        } else if other(c) || (c == ' ' && i + 1 < n && other(ch[i + 1])) {
            i += 1;
            while i < n && other(ch[i]) {
                i += 1;
            }
            while i < n && newline(ch[i]) {
                i += 1;
            }
        } else {
            // Whitespace run.
            let mut j = i;
            while j < n && space(ch[j]) {
                j += 1;
            }
            if let Some(last_nl) = (i..j).rev().find(|&k| newline(ch[k])) {
                i = last_nl + 1;
            } else if j < n && j - i > 1 {
                i = j - 1;
            } else {
                i = j;
            }
        }
        out.push(ch[start..i].iter().collect());
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let list = |key: &str| match g.metadata(key) {
            Some(GgufValue::Array(v)) => Ok(v),
            _ => Err(format!("missing {key}")),
        };
        let tokens = list("tokenizer.ggml.tokens")?;
        let merges = list("tokenizer.ggml.merges")?;
        if tokens.len() >= u32::MAX as usize {
            return Err("vocabulary too large".into());
        }
        let mut text = String::new();
        let mut offs = Vec::with_capacity(tokens.len() + 1);
        offs.push(0u32);
        for t in tokens {
            text.push_str(t.as_str().unwrap_or(""));
            offs.push(u32::try_from(text.len()).map_err(|_| "vocabulary text too large")?);
        }
        let tok = |i: usize| &text[offs[i] as usize..offs[i + 1] as usize];
        // Lowest id wins for duplicate strings, as a first-insert map would give.
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
        for i in 0..tokens.len() {
            ids.entry(tok(i)).or_insert(i as u32);
        }
        let to_char = byte_chars();
        let mut byte_id = [u32::MAX; 256];
        let mut buf = [0u8; 4];
        for (b, c) in to_char.iter().enumerate() {
            if let Some(&id) = ids.get(&*c.encode_utf8(&mut buf)) {
                byte_id[b] = id;
            }
        }
        let mut table = HashMap::with_capacity(merges.len());
        let mut joined = String::new();
        for (rank, m) in merges.iter().enumerate() {
            let Some((a, b)) = m.as_str().unwrap_or("").split_once(' ') else {
                continue;
            };
            joined.clear();
            joined.push_str(a);
            joined.push_str(b);
            if let (Some(&ia), Some(&ib), Some(&im)) =
                (ids.get(a), ids.get(b), ids.get(joined.as_str()))
            {
                table.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }
        drop(ids);
        let from_char = to_char
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        Ok(Self {
            text,
            offs,
            byte_id,
            merges: table,
            from_char,
        })
    }

    fn token(&self, id: usize) -> Option<&str> {
        let (a, b) = (*self.offs.get(id)?, *self.offs.get(id + 1)?);
        Some(&self.text[a as usize..b as usize])
    }

    /// Bytes of the tables the tokenizer keeps (text, offsets and the merge table's entries).
    pub fn resident_bytes(&self) -> usize {
        self.text.len() + self.offs.len() * 4 + self.merges.capacity() * 20
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        let mut parts: Vec<u32> = Vec::new();
        for word in pre_tokenize(text) {
            parts.clear();
            for b in word.bytes() {
                let id = self.byte_id[b as usize];
                if id == u32::MAX {
                    return Err(format!("no token for byte {b:#04x}"));
                }
                parts.push(id);
            }
            loop {
                // Lowest rank wins; among equal ranks, the leftmost pair.
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..parts.len().saturating_sub(1) {
                    if let Some(&(r, merged)) = self.merges.get(&(parts[i], parts[i + 1]))
                        && best.is_none_or(|(br, _, _)| r < br)
                    {
                        best = Some((r, i, merged));
                    }
                }
                let Some((_, i, merged)) = best else { break };
                parts[i] = merged;
                parts.remove(i + 1);
            }
            out.extend(parts.iter().map(|p| *p as usize));
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(t) = self.token(*id) {
                for c in t.chars() {
                    if let Some(b) = self.from_char.get(&c) {
                        bytes.push(*b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Teacher-forced parity of the optimized path against the reference on one sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceParity {
    pub positions: usize,
    pub argmax_matches: usize,
    pub max_logit_abs_err: f32,
    pub nll_ref: f64,
    pub nll_opt: f64,
    pub ref_secs: f64,
    pub opt_secs: f64,
}

/// One teacher-forced position: both paths' argmax and NLL of the actual next token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepRecord {
    pub ref_argmax: usize,
    pub opt_argmax: usize,
    pub nll_ref: f64,
    pub nll_opt: f64,
    /// Reference top-1 minus top-2 logit: how close the reference itself was to a tie.
    pub ref_margin: f32,
}

/// Largest logit minus the second largest.
pub fn top2_margin(v: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for x in v {
        if *x > a {
            b = a;
            a = *x;
        } else if *x > b {
            b = *x;
        }
    }
    a - b
}

/// Greedy-decodes `n_new` tokens with the reference path, then replays the same sequence through
/// the optimized path and compares the next-token argmax, the logits and the NLL at every step.
/// Returns the reference continuation and the parity counters.
pub fn greedy_parity(
    model: &Qwen2Model,
    prompt: &[usize],
    n_new: usize,
    backend: &dyn ComputeBackend,
) -> Result<(Vec<usize>, SequenceParity, Vec<StepRecord>), String> {
    let (cont, mut runs) = greedy_parity_paths(model, prompt, n_new, &[Path::Optimized(backend)])?;
    let (p, steps) = runs.remove(0);
    Ok((cont, p, steps))
}

/// Parity counters and per-position records of one candidate path.
pub type PathRun = (SequenceParity, Vec<StepRecord>);

/// [`greedy_parity`] for several candidate paths against one reference decode.
pub fn greedy_parity_paths<'s>(
    model: &'s Qwen2Model,
    prompt: &[usize],
    n_new: usize,
    paths: &[Path<'s>],
) -> Result<(Vec<usize>, Vec<PathRun>), String> {
    if prompt.is_empty() {
        return Err("empty prompt".into());
    }
    with_pool(0, |pool| {
        greedy_parity_pooled(model, prompt, n_new, paths, pool)
    })
}

fn greedy_parity_pooled<'s>(
    model: &'s Qwen2Model,
    prompt: &[usize],
    n_new: usize,
    paths: &[Path<'s>],
    pool: &Pool<'s>,
) -> Result<(Vec<usize>, Vec<PathRun>), String> {
    let total = prompt.len().checked_add(n_new).ok_or("length overflow")?;
    let mut cache = model.new_cache(total)?;
    let mut seq = prompt.to_vec();
    let mut ref_logits = Vec::with_capacity(total);
    let t0 = std::time::Instant::now();
    for pos in 0..total - 1 {
        let l = model.forward_pooled(seq[pos], &mut cache, Path::Reference, pool)?;
        if pos + 1 >= seq.len() {
            seq.push(argmax(&l));
        }
        ref_logits.push(l);
    }
    let ref_secs = t0.elapsed().as_secs_f64();
    let mut runs = Vec::with_capacity(paths.len());
    for path in paths {
        let mut cache = model.new_cache(total)?;
        let mut p = SequenceParity {
            positions: 0,
            argmax_matches: 0,
            max_logit_abs_err: 0.0,
            nll_ref: 0.0,
            nll_opt: 0.0,
            ref_secs,
            opt_secs: 0.0,
        };
        let mut steps = Vec::with_capacity(total - 1);
        let t1 = std::time::Instant::now();
        for pos in 0..total - 1 {
            let l = model.forward_pooled(seq[pos], &mut cache, *path, pool)?;
            let r = &ref_logits[pos];
            let next = seq[pos + 1];
            p.positions += 1;
            p.argmax_matches += usize::from(argmax(&l) == argmax(r));
            p.max_logit_abs_err = l
                .iter()
                .zip(r)
                .fold(p.max_logit_abs_err, |m, (a, b)| m.max((a - b).abs()));
            let step = StepRecord {
                ref_argmax: argmax(r),
                opt_argmax: argmax(&l),
                nll_ref: nll(r, next),
                nll_opt: nll(&l, next),
                ref_margin: top2_margin(r),
            };
            p.nll_ref += step.nll_ref;
            p.nll_opt += step.nll_opt;
            steps.push(step);
        }
        p.opt_secs = t1.elapsed().as_secs_f64();
        runs.push((p, steps));
    }
    Ok((seq[prompt.len()..].to_vec(), runs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuSwarBackend, f32_to_f16};
    use std::io::Cursor;

    struct Rng(u64);
    impl Rng {
        fn step(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f(&mut self) -> f32 {
            (self.step() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// Builds a tiny random qwen2 GGUF (2 layers, dim 64, 4 heads, 2 KV heads, vocab 96).
    fn tiny_model() -> Vec<u8> {
        let (dim, ffn, kv, vocab, layers) = (64u64, 128u64, 32u64, 96u64, 2usize);
        let mut rng = Rng(42);
        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let q4 = |rows: u64, cols: u64, rng: &mut Rng| {
            let mut out = Vec::new();
            for _ in 0..rows * cols / 32 {
                out.extend_from_slice(&f32_to_f16(0.02 + rng.f().abs() * 0.04).to_le_bytes());
                for _ in 0..16 {
                    out.push((rng.step() & 0xFF) as u8);
                }
            }
            out
        };
        let f32s = |n: u64, base: f32, rng: &mut Rng| -> Vec<u8> {
            (0..n)
                .flat_map(|_| (base + rng.f() * 0.1).to_le_bytes())
                .collect()
        };
        tensors.push((
            "token_embd.weight".into(),
            vec![dim, vocab],
            2,
            q4(vocab, dim, &mut rng),
        ));
        for i in 0..layers {
            let p = format!("blk.{i}");
            tensors.push((
                format!("{p}.attn_norm.weight"),
                vec![dim],
                0,
                f32s(dim, 1.0, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_q.weight"),
                vec![dim, dim],
                2,
                q4(dim, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_q.bias"),
                vec![dim],
                0,
                f32s(dim, 0.0, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_k.weight"),
                vec![dim, kv],
                2,
                q4(kv, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_k.bias"),
                vec![kv],
                0,
                f32s(kv, 0.0, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_v.weight"),
                vec![dim, kv],
                2,
                q4(kv, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_v.bias"),
                vec![kv],
                0,
                f32s(kv, 0.0, &mut rng),
            ));
            tensors.push((
                format!("{p}.attn_output.weight"),
                vec![dim, dim],
                2,
                q4(dim, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.ffn_norm.weight"),
                vec![dim],
                0,
                f32s(dim, 1.0, &mut rng),
            ));
            tensors.push((
                format!("{p}.ffn_gate.weight"),
                vec![dim, ffn],
                2,
                q4(ffn, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.ffn_up.weight"),
                vec![dim, ffn],
                2,
                q4(ffn, dim, &mut rng),
            ));
            tensors.push((
                format!("{p}.ffn_down.weight"),
                vec![ffn, dim],
                2,
                q4(dim, ffn, &mut rng),
            ));
        }
        tensors.push((
            "output_norm.weight".into(),
            vec![dim],
            0,
            f32s(dim, 1.0, &mut rng),
        ));
        // Q8_0 LM head, as in llama.cpp Q4_0 files.
        let mut head = Vec::new();
        for _ in 0..vocab * dim / 32 {
            head.extend_from_slice(&f32_to_f16(0.01).to_le_bytes());
            for _ in 0..32 {
                head.push((rng.step() & 0xFF) as u8);
            }
        }
        tensors.push(("output.weight".into(), vec![dim, vocab], 8, head));

        let mut toks: Vec<String> = ["a", "b", "Ġ", "ab", "Ġab", "!", "1", "2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        while toks.len() < vocab as usize {
            toks.push(format!("<t{}>", toks.len()));
        }
        let mut kvs = Vec::new();
        let mut n_kv = 0u64;
        let kv_u32 = |kvs: &mut Vec<u8>, k: &str, v: u32| {
            put_str(kvs, k);
            kvs.extend_from_slice(&4u32.to_le_bytes());
            kvs.extend_from_slice(&v.to_le_bytes());
        };
        put_str(&mut kvs, "general.architecture");
        kvs.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut kvs, "qwen2");
        n_kv += 1;
        for (k, v) in [
            ("qwen2.block_count", layers as u32),
            ("qwen2.embedding_length", dim as u32),
            ("qwen2.feed_forward_length", ffn as u32),
            ("qwen2.attention.head_count", 4),
            ("qwen2.attention.head_count_kv", 2),
        ] {
            kv_u32(&mut kvs, k, v);
            n_kv += 1;
        }
        for (key, list) in [
            ("tokenizer.ggml.tokens", toks.clone()),
            (
                "tokenizer.ggml.merges",
                vec!["a b".to_string(), "Ġ ab".to_string()],
            ),
        ] {
            put_str(&mut kvs, key);
            kvs.extend_from_slice(&9u32.to_le_bytes());
            kvs.extend_from_slice(&8u32.to_le_bytes());
            kvs.extend_from_slice(&(list.len() as u64).to_le_bytes());
            for s in &list {
                put_str(&mut kvs, s);
            }
            n_kv += 1;
        }

        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kvs);
        let mut off = 0usize;
        let mut offs = Vec::new();
        for t in &tensors {
            offs.push(off);
            off = (off + t.3.len()).div_ceil(32) * 32;
        }
        for (t, o) in tensors.iter().zip(&offs) {
            put_str(&mut out, &t.0);
            out.extend_from_slice(&(t.1.len() as u32).to_le_bytes());
            for d in &t.1 {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.2.to_le_bytes());
            out.extend_from_slice(&(*o as u64).to_le_bytes());
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        let base = out.len();
        for (t, o) in tensors.iter().zip(&offs) {
            out.resize(base + o, 0);
            out.extend_from_slice(&t.3);
        }
        out
    }

    fn load_tiny() -> (Qwen2Model, Tokenizer) {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes);
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        (
            Qwen2Model::load(&g, &mut r, &lim).unwrap(),
            Tokenizer::from_gguf(&g).unwrap(),
        )
    }

    #[test]
    fn loads_config_and_runs_both_paths_with_close_logits() {
        let (m, _) = load_tiny();
        assert_eq!(
            (
                m.cfg.n_layer,
                m.cfg.dim,
                m.cfg.head_dim,
                m.cfg.n_kv_head,
                m.cfg.vocab
            ),
            (2, 64, 16, 2, 96)
        );
        let (cont, p, steps) = greedy_parity(&m, &[3, 4, 5], 6, &CpuSwarBackend).unwrap();
        assert_eq!(steps.len(), p.positions);
        assert_eq!(
            steps
                .iter()
                .filter(|s| s.ref_argmax == s.opt_argmax)
                .count(),
            p.argmax_matches
        );
        assert_eq!(
            &cont[..],
            &steps[2..].iter().map(|s| s.ref_argmax).collect::<Vec<_>>()[..]
        );
        assert_eq!((cont.len(), p.positions), (6, 8));
        assert!(p.nll_ref.is_finite() && p.nll_opt.is_finite());
        let mut c = m.new_cache(1).unwrap();
        let scale = m
            .forward(3, &mut c, Path::Reference)
            .unwrap()
            .iter()
            .fold(0.0f32, |a, v| a.max(v.abs()));
        println!("logit scale {scale} max abs err {}", p.max_logit_abs_err);
        assert!(
            p.max_logit_abs_err < 0.05 * scale,
            "max abs err {} vs scale {scale}",
            p.max_logit_abs_err
        );
        assert!(p.argmax_matches * 4 >= p.positions * 3, "{p:?}");
    }

    #[test]
    fn q8_q8_row_dot_matches_the_f64_dot_on_quantized_inputs() {
        let mut rng = Rng(21);
        let mut row = Vec::new();
        for _ in 0..4 {
            row.extend_from_slice(&f32_to_f16(0.02).to_le_bytes());
            for _ in 0..32 {
                row.push((rng.step() & 0xFF) as u8);
            }
        }
        let x: Vec<f32> = (0..128).map(|_| rng.f()).collect();
        let xq = quantize_row_q8_0(&x);
        let deq: Vec<f32> = xq
            .iter()
            .flat_map(|b| {
                b.qs.iter()
                    .map(move |q| f32::from(*q) * f16_to_f32(b.d_bits))
            })
            .collect();
        let exact = q8_row_dot_f64(&row, &deq);
        let got = f64::from(q8_0_row_dot(&row, &xq));
        assert!(
            (got - exact).abs() < 1e-4 * exact.abs().max(1.0),
            "{got} vs {exact}"
        );
    }

    #[test]
    fn pooled_forward_is_bit_exact_with_spawned_threads() {
        let (m, _) = load_tiny();
        let b = CpuSwarBackend;
        for threads in [1usize, 3, 4] {
            with_pool(threads, |pool| {
                assert_eq!(pool.threads(), threads);
                for path in [Path::Reference, Path::Optimized(&b), Path::Mixed(&b)] {
                    let (mut c1, mut c2) = (m.new_cache(4).unwrap(), m.new_cache(4).unwrap());
                    for t in [3usize, 4, 5, 6] {
                        let a = m.forward(t, &mut c1, path).unwrap();
                        let p = m.forward_pooled(t, &mut c2, path, pool).unwrap();
                        assert_eq!(
                            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            p.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn prefill_is_bit_exact_with_token_by_token_forward() {
        let (m, _) = load_tiny();
        let b = CpuSwarBackend;
        let toks = [3usize, 4, 5, 6, 7, 1, 2];
        for path in [Path::Reference, Path::Optimized(&b), Path::Mixed(&b)] {
            // Token by token.
            let mut c1 = m.new_cache(10).unwrap();
            let mut last = Vec::new();
            for t in toks {
                last = m.forward(t, &mut c1, path).unwrap();
            }
            let next1 = m.forward(2, &mut c1, path).unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            // One batch, spawned threads and pool; also split in two batches.
            let mut c2 = m.new_cache(10).unwrap();
            let pre = m.prefill(&toks, &mut c2, path, None).unwrap();
            assert_eq!(bits(&pre), bits(&last));
            assert_eq!(c2.len, toks.len());
            for li in 0..m.cfg.n_layer {
                let f = |b: &KvBuf| match b {
                    KvBuf::F32(v) => bits(&v[..7 * 32]),
                    KvBuf::F16(_) => unreachable!(),
                };
                assert_eq!(f(&c1.k[li]), f(&c2.k[li]));
                assert_eq!(f(&c1.v[li]), f(&c2.v[li]));
            }
            assert_eq!(bits(&m.forward(2, &mut c2, path).unwrap()), bits(&next1));
            with_pool(3, |pool| {
                let mut c3 = m.new_cache(10).unwrap();
                m.prefill(&toks[..3], &mut c3, path, Some(pool)).unwrap();
                let pre3 = m.prefill(&toks[3..], &mut c3, path, Some(pool)).unwrap();
                assert_eq!(bits(&pre3), bits(&last));
            });
        }
    }

    #[test]
    fn prefill_rejects_bad_batches() {
        let (m, _) = load_tiny();
        let mut c = m.new_cache(4).unwrap();
        assert!(m.prefill(&[], &mut c, Path::Reference, None).is_err());
        assert!(m.prefill(&[1, 96], &mut c, Path::Reference, None).is_err());
        assert!(
            m.prefill(&[1, 2, 3, 4, 5], &mut c, Path::Reference, None)
                .is_err()
        );
        assert_eq!(c.len, 0);
    }

    #[test]
    fn matmul_of_n_inputs_equals_n_matvecs() {
        let (m, _) = load_tiny();
        let b = CpuSwarBackend;
        let mut rng = Rng(8);
        let xs: Vec<f32> = (0..3 * 64).map(|_| rng.f()).collect();
        let w = m.layers[0].w_gate.get().unwrap(); // 128 x 64
        let w = w.get();
        for path in [Path::Reference, Path::Optimized(&b)] {
            let mut batched = vec![0.0f32; 3 * 128];
            w.matmul(&xs, None, 3, path, &mut batched);
            for p in 0..3 {
                let mut one = vec![0.0f32; 128];
                w.matvec(&xs[p * 64..(p + 1) * 64], None, path, &mut one);
                assert_eq!(one, batched[p * 128..(p + 1) * 128]);
            }
        }
    }

    #[test]
    fn pool_matvec_splits_large_matrices_exactly() {
        // 1300 rows > the 512-row serial cutoff, with a row count that does not divide evenly.
        let mut rng = Rng(4);
        let (rows, cols) = (1300usize, 64usize);
        let data: Vec<f32> = (0..rows * cols).map(|_| rng.f()).collect();
        let m = Matrix::F32 { rows, cols, data };
        let x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let mut a = vec![0.0f32; rows];
        m.matvec(&x, None, Path::Reference, &mut a);
        with_pool(3, |pool| {
            let mut b = vec![0.0f32; rows];
            pool.matvec(&m, &x, None, Path::Reference, &mut b);
            assert_eq!(a, b);
            // Three inputs at once, split over the workers, equal three single matvecs.
            let xs: Vec<f32> = x.iter().chain(&x).chain(&x).map(|v| v * 0.5).collect();
            let mut many = vec![0.0f32; 3 * rows];
            pool.matmul(&m, &xs, None, 3, Path::Reference, &mut many);
            let mut one = vec![0.0f32; rows];
            m.matvec(&xs[..cols], None, Path::Reference, &mut one);
            for p in 0..3 {
                assert_eq!(one, many[p * rows..(p + 1) * rows]);
            }
            // The same split on a matrix owned by the call (as read from the file).
            let shared = MatRef::Shared(Arc::new(Matrix::F32 {
                rows,
                cols,
                data: match &m {
                    Matrix::F32 { data, .. } => data.clone(),
                    _ => unreachable!(),
                },
            }));
            let mut c = vec![0.0f32; 3 * rows];
            pool.matmul_ref(shared, &xs, None, 3, Path::Reference, &mut c);
            assert_eq!(many, c);
        });
    }

    #[test]
    fn top2_margin_handles_ties_and_order() {
        assert_eq!(top2_margin(&[1.0, 3.0, 2.5]), 0.5);
        assert_eq!(top2_margin(&[3.0, 3.0, 1.0]), 0.0);
        assert_eq!(top2_margin(&[-1.0, -4.0]), 3.0);
    }

    #[test]
    fn mixed_path_runs_and_sits_between_reference_and_optimized() {
        let (m, _) = load_tiny();
        let b = CpuSwarBackend;
        let (cont, runs) = greedy_parity_paths(
            &m,
            &[3, 4, 5],
            6,
            &[Path::Optimized(&b), Path::Mixed(&b), Path::Reference],
        )
        .unwrap();
        assert_eq!((cont.len(), runs.len()), (6, 3));
        // The reference replayed against itself is exact.
        assert_eq!(runs[2].0.argmax_matches, runs[2].0.positions);
        assert_eq!(runs[2].0.max_logit_abs_err, 0.0);
        assert!(runs[1].0.max_logit_abs_err.is_finite() && runs[1].0.nll_opt.is_finite());
    }

    #[test]
    fn probe_records_every_block_and_site_without_changing_logits() {
        let (m, _) = load_tiny();
        let backend = CpuSwarBackend;
        let mut probe = Probe::new(&backend);
        let (mut c1, mut c2) = (m.new_cache(3).unwrap(), m.new_cache(3).unwrap());
        for t in [3usize, 4, 5] {
            let plain = m.forward(t, &mut c1, Path::Reference).unwrap();
            let probed = m
                .forward_probed(t, &mut c2, Path::Reference, &mut probe)
                .unwrap();
            assert_eq!(plain, probed);
        }
        assert_eq!(probe.residuals.len(), 3 * 2 * m.cfg.n_layer);
        for i in 0..PROBE_SITES.len() {
            assert!(probe.site_ref2[i] > 0.0 && probe.site_err2[i] >= 0.0);
            assert!(probe.site_err2[i] < 0.01 * probe.site_ref2[i], "site {i}");
        }
        // The Q8_0 head now quantizes its input on the optimized path too, so it has a small error.
        assert!(probe.site_err2[7] > 0.0);
    }

    #[test]
    fn greedy_text_is_the_same_with_the_head_read_from_the_file() {
        use lean_head::{FileRows, LeanHead, directions, states};
        let bytes = tiny_model();
        let file = std::env::temp_dir().join(format!("lean-head-{}.gguf", std::process::id()));
        std::fs::write(&file, &bytes).unwrap();
        let lim = GgufLimits::default();
        let mut r = std::fs::File::open(&file).unwrap();
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let ram = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let lean = Qwen2Model::load_without_head(&g, &mut r, &lim).unwrap();
        assert!(lean.resident_bytes() < ram.resident_bytes());
        let b = CpuSwarBackend;
        let path = Path::Optimized(&b);
        // The evicted model must refuse to use the embedding as if the head were tied.
        assert!(
            lean.forward(3, &mut lean.new_cache(1).unwrap(), path)
                .is_err()
        );
        let dirs = directions(&states(&lean, &[3, 4, 5, 6], path).unwrap(), 2);
        let (src, rows, cols) = FileRows::open(&g, std::fs::File::open(&file).unwrap()).unwrap();
        let head = LeanHead::build(src, rows, cols, lean.embedding().unwrap(), dirs).unwrap();
        for first in 0..rows {
            let (mut c1, mut c2) = (ram.new_cache(12).unwrap(), lean.new_cache(12).unwrap());
            let (mut a, mut t) = (first, first);
            for _ in 0..12 {
                a = argmax(&ram.forward(a, &mut c1, path).unwrap());
                let h = lean.forward_hidden(t, &mut c2, path, None, None).unwrap();
                t = head.greedy(&h).unwrap().0;
                assert_eq!(a, t);
            }
        }
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn rows8_kernel_gives_the_same_bits_token_by_token_and_in_batches() {
        let (m, _) = load_tiny();
        let ids: Vec<usize> = (0..11).map(|i| (i * 7 + 3) % 96).collect();
        let (swar, wide) = (CpuSwarBackend, crate::rows8::CpuRows8Backend);
        let mut c = m.new_cache(ids.len()).unwrap();
        let mut one = Vec::new();
        for t in &ids {
            one.extend(
                m.forward_hidden(*t, &mut c, Path::Optimized(&swar), None, None)
                    .unwrap(),
            );
        }
        for split in [1usize, 4, 11] {
            let mut c = m.new_cache(ids.len()).unwrap();
            let mut all = Vec::new();
            for part in ids.chunks(split) {
                all.extend(
                    m.hidden_batch(part, &mut c, Path::Optimized(&wide), None)
                        .unwrap(),
                );
            }
            assert!(
                one.iter()
                    .zip(&all)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(one.len(), all.len());
        }
    }

    #[test]
    fn reference_forward_is_deterministic_and_uses_the_cache() {
        let (m, _) = load_tiny();
        let mut c1 = m.new_cache(4).unwrap();
        let mut c2 = m.new_cache(4).unwrap();
        let a0 = m.forward(3, &mut c1, Path::Reference).unwrap();
        let b0 = m.forward(3, &mut c2, Path::Reference).unwrap();
        assert_eq!(a0, b0);
        // Same token at another position sees the earlier one and RoPE, so the logits change.
        let a1 = m.forward(3, &mut c1, Path::Reference).unwrap();
        assert_ne!(a0, a1);
        assert_eq!(c1.len, 2);
        assert!(m.forward(96, &mut c1, Path::Reference).is_err());
        let mut full = m.new_cache(1).unwrap();
        m.forward(1, &mut full, Path::Reference).unwrap();
        assert!(m.forward(1, &mut full, Path::Reference).is_err());
    }

    #[test]
    fn rope_keeps_norms_and_is_identity_at_position_zero() {
        let (m, _) = load_tiny();
        let mut rng = Rng(9);
        let orig: Vec<f32> = (0..64).map(|_| rng.f()).collect();
        let mut v = orig.clone();
        m.rope(&mut v, 4, 0);
        assert_eq!(v, orig);
        m.rope(&mut v, 4, 17);
        for h in 0..4 {
            let n0: f32 = orig[h * 16..h * 16 + 16].iter().map(|x| x * x).sum();
            let n1: f32 = v[h * 16..h * 16 + 16].iter().map(|x| x * x).sum();
            assert!((n0 - n1).abs() < 1e-4);
        }
    }

    #[test]
    fn tokenizer_merges_by_rank_and_round_trips_bytes() {
        let (_, t) = load_tiny();
        assert_eq!(t.encode("ab ab").unwrap(), vec![3, 4]);
        assert_eq!(t.encode("ab!12").unwrap(), vec![3, 5, 6, 7]);
        assert_eq!(t.decode(&[3, 4, 5]), "ab ab!");
        assert!(t.encode("z").is_err());
        assert_eq!(
            pre_tokenize("The capital  is 42!\n"),
            vec!["The", " capital", " ", " is", " ", "4", "2", "!\n"]
        );
        assert_eq!(pre_tokenize("a\u{0345}b"), vec!["a", "\u{0345}b"]);
        assert_eq!(pre_tokenize("a\u{2160}b"), vec!["a", "\u{2160}", "b"]);
        assert_eq!(pre_tokenize("man's"), vec!["man", "'s"]);
        assert_eq!(pre_tokenize("I'LL go"), vec!["I", "'LL", " go"]);
        assert_eq!(
            pre_tokenize("(ok) \"hi\""),
            vec!["(ok", ")", " \"", "hi", "\""]
        );
        assert_eq!(pre_tokenize("a\n\n  b"), vec!["a", "\n\n", " ", " b"]);
        assert_eq!(pre_tokenize("x   "), vec!["x", "   "]);
    }

    #[test]
    fn rejects_wrong_architecture_and_shapes() {
        let mut bytes = tiny_model();
        let at = bytes.windows(5).position(|w| w == b"qwen2").unwrap();
        bytes[at..at + 5].copy_from_slice(b"llama");
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes);
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        assert!(Qwen2Model::load(&g, &mut r, &lim).is_err());
    }

    fn vm_hwm_kib() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        line.split_whitespace().nth(1)?.parse().ok()
    }

    #[test]
    fn embedding_on_disk_is_bit_exact_and_frees_its_bytes() {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes.clone());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let resident = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let mut disk = Qwen2Model::load(&g, &mut Cursor::new(bytes.clone()), &lim).unwrap();
        let before = disk.resident_bytes();
        let freed = disk.stream_embedding(&g, Cursor::new(bytes)).unwrap();
        assert!(disk.embedding_on_disk());
        assert_eq!(freed, 96 * 64 / 32 * 18);
        assert_eq!(disk.resident_bytes(), before - freed);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let be = CpuSwarBackend;
        for path in [Path::Reference, Path::Optimized(&be)] {
            let (mut c1, mut c2) = (resident.new_cache(8).unwrap(), disk.new_cache(8).unwrap());
            for t in [3usize, 95, 0, 41] {
                let a = resident.forward(t, &mut c1, path).unwrap();
                let b = disk.forward(t, &mut c2, path).unwrap();
                assert_eq!(bits(&a), bits(&b));
            }
            let a = resident.prefill(&[7, 8, 9], &mut c1, path, None).unwrap();
            let b = disk.prefill(&[7, 8, 9], &mut c2, path, None).unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        // Out of range and a second call.
        assert!(
            disk.forward(96, &mut disk.new_cache(2).unwrap(), Path::Reference)
                .is_err()
        );
        assert_eq!(
            disk.stream_embedding(&g, Cursor::new(Vec::new())).unwrap(),
            0
        );
    }

    #[test]
    fn evicted_head_allows_streaming_the_embedding() {
        let lim = GgufLimits::default();
        let mut r = Cursor::new(tiny_model());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let mut m = Qwen2Model::load_without_head(&g, &mut r, &lim).unwrap();
        assert!(m.stream_embedding(&g, r).unwrap() > 0);
        assert!(m.embedding_on_disk());
        assert!(m.resident_head().is_none());
    }

    #[test]
    fn tied_q8_embedding_and_head_can_share_disk_rows() {
        let lim = GgufLimits::default();
        let mut r = Cursor::new(tiny_model());
        let mut g = GgufFile::read_header(&mut r, &lim).unwrap();
        g.tensors.retain(|t| t.name != "token_embd.weight");
        let head = g
            .tensors
            .iter_mut()
            .find(|t| t.name == "output.weight")
            .unwrap();
        head.name = "token_embd.weight".into();
        let ram = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let st = Streaming {
            embedding: true,
            head: true,
            layers: false,
        };
        let disk = Qwen2Model::load_streaming(&g, r, &lim, st).unwrap();
        assert!(disk.embedding_on_disk());
        assert!(disk.resident_bytes() < ram.resident_bytes());
        let logits = |m: &Qwen2Model| {
            m.forward(3, &mut m.new_cache(1).unwrap(), Path::Reference)
                .unwrap()
        };
        assert_eq!(logits(&ram), logits(&disk));
    }

    #[test]
    fn embedding_on_disk_refuses_a_tied_head_and_reports_read_errors() {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes.clone());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let mut m = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let head = m.output.take();
        assert!(m.stream_embedding(&g, Cursor::new(bytes)).is_err());
        assert!(!m.embedding_on_disk());
        m.output = head;
        // A source that is too short gives an error, not a panic or garbage.
        m.stream_embedding(&g, Cursor::new(vec![0u8; 16])).unwrap();
        let mut c = m.new_cache(2).unwrap();
        assert!(m.forward(1, &mut c, Path::Reference).is_err());
        assert!(m.prefill(&[1], &mut c, Path::Reference, None).is_err());
    }

    #[test]
    fn cache_rejects_oversized_lengths_and_dimensions() {
        let (mut m, _) = load_tiny();
        assert!(m.new_cache(KvCache::MAX_POSITIONS + 1).is_err());
        assert!(m.new_cache_with(usize::MAX, KvFormat::F16).is_err());
        m.cfg.head_dim = usize::MAX;
        assert!(m.new_cache(2).is_err());
    }

    #[test]
    fn shared_prefix_cache_is_bit_exact_and_stores_the_prefix_once() {
        let (m, _) = load_tiny();
        let be = CpuSwarBackend;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let prompt = [5usize, 17, 33, 2, 64, 90, 11];
        let tails: [&[usize]; 3] = [&[1, 2, 3], &[40], &[95, 0, 7, 8]];
        for path in [Path::Reference, Path::Optimized(&be)] {
            let mut shared = m.new_cache(prompt.len()).unwrap();
            m.prefill(&prompt, &mut shared, path, None).unwrap();
            let shared = Arc::new(shared);
            for tail in tails {
                let mut private = m.new_cache(prompt.len() + tail.len()).unwrap();
                m.prefill(&prompt, &mut private, path, None).unwrap();
                let mut forked = KvCache::fork(&shared, tail.len()).unwrap();
                assert_eq!(forked.len, prompt.len());
                for t in tail {
                    let a = m.forward(*t, &mut private, path).unwrap();
                    let b = m.forward(*t, &mut forked, path).unwrap();
                    assert_eq!(bits(&a), bits(&b));
                }
                // Full: the fork has room for exactly its tail.
                assert!(m.forward(1, &mut forked, path).is_err());
                // Only the tail is stored in the fork.
                assert_eq!(
                    forked.own_bytes() * prompt.len(),
                    shared.own_bytes() * tail.len()
                );
            }
            // Batched prefill on a fork, and a fork of a fork.
            let mut f1 = KvCache::fork(&shared, 3).unwrap();
            let mut p1 = m.new_cache(prompt.len() + 3).unwrap();
            m.prefill(&prompt, &mut p1, path, None).unwrap();
            let a = m.prefill(&[9, 10], &mut p1, path, None).unwrap();
            let b = m.prefill(&[9, 10], &mut f1, path, None).unwrap();
            assert_eq!(bits(&a), bits(&b));
            let f1 = Arc::new(f1);
            let mut f2 = KvCache::fork(&f1, 2).unwrap();
            let a = m.forward(44, &mut p1, path).unwrap();
            let b = m.forward(44, &mut f2, path).unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        // An empty prefix and a zero-length fork.
        let empty = Arc::new(m.new_cache(0).unwrap());
        let mut f = KvCache::fork(&empty, 2).unwrap();
        let mut p = m.new_cache(2).unwrap();
        assert_eq!(
            bits(&m.forward(3, &mut f, Path::Reference).unwrap()),
            bits(&m.forward(3, &mut p, Path::Reference).unwrap())
        );
        let mut z = KvCache::fork(&empty, 0).unwrap();
        assert_eq!(z.own_bytes(), 0);
        assert!(m.forward(3, &mut z, Path::Reference).is_err());
        assert!(KvCache::fork(&empty, usize::MAX).is_err());
        assert!(KvCache::fork(&empty, KvCache::MAX_POSITIONS + 1).is_err());
    }

    #[test]
    fn weights_on_disk_are_bit_exact_and_free_their_bytes() {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes.clone());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let resident = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let mut disk = Qwen2Model::load(&g, &mut Cursor::new(bytes.clone()), &lim).unwrap();
        let before = disk.resident_bytes();
        let freed = disk.stream_weights(&g, Cursor::new(bytes.clone())).unwrap();
        // 2 layers of q (64x64), k and v (32x64), output (64x64), gate and up (128x64), down (64x128), Q4_0.
        assert_eq!(
            freed,
            2 * (64 * 64 * 2 + 32 * 64 * 2 + 128 * 64 * 3) / 32 * 18
        );
        assert_eq!(disk.resident_bytes(), before - freed);
        assert_eq!(disk.stream_weights(&g, Cursor::new(Vec::new())).unwrap(), 0);
        disk.stream_embedding(&g, Cursor::new(bytes)).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let be = CpuSwarBackend;
        for path in [Path::Reference, Path::Optimized(&be), Path::Mixed(&be)] {
            let (mut c1, mut c2) = (resident.new_cache(9).unwrap(), disk.new_cache(9).unwrap());
            for t in [3usize, 95, 0] {
                let a = resident.forward(t, &mut c1, path).unwrap();
                let b = disk.forward(t, &mut c2, path).unwrap();
                assert_eq!(bits(&a), bits(&b));
            }
            let a = resident.prefill(&[7, 8, 9], &mut c1, path, None).unwrap();
            let b = disk.prefill(&[7, 8, 9], &mut c2, path, None).unwrap();
            assert_eq!(bits(&a), bits(&b));
            with_pool(3, |pool| {
                let a = resident.forward_pooled(4, &mut c1, path, pool).unwrap();
                let b = disk.forward_pooled(4, &mut c2, path, pool).unwrap();
                assert_eq!(bits(&a), bits(&b));
                let a = resident
                    .prefill(&[1, 2], &mut c1, path, Some(pool))
                    .unwrap();
                let b = disk.prefill(&[1, 2], &mut c2, path, Some(pool)).unwrap();
                assert_eq!(bits(&a), bits(&b));
            });
        }
    }

    #[test]
    fn weights_on_disk_report_read_errors_and_refuse_another_file() {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes.clone());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let mut m = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        m.stream_weights(&g, Cursor::new(vec![0u8; 64])).unwrap();
        let mut c = m.new_cache(2).unwrap();
        assert!(m.forward(1, &mut c, Path::Reference).is_err());
        assert!(m.prefill(&[1], &mut c, Path::Reference, None).is_err());
        // A header whose shapes differ from the loaded model is refused before anything moves.
        let mut fresh = Qwen2Model::load(&g, &mut Cursor::new(bytes.clone()), &lim).unwrap();
        if let Weight::Resident(Matrix::Q4_0 { cols, .. }) = &mut fresh.layers[0].wq {
            *cols = 32;
        }
        assert!(
            fresh
                .stream_weights(&g, Cursor::new(bytes.clone()))
                .is_err()
        );
        let mut fresh = Qwen2Model::load(&g, &mut Cursor::new(bytes.clone()), &lim).unwrap();
        if let Embedding::Resident(Matrix::Q4_0 { rows, .. }) = &mut fresh.embd {
            *rows = 10;
        }
        assert!(fresh.stream_embedding(&g, Cursor::new(bytes)).is_err());
    }

    #[test]
    fn f16_rounding_is_nearest_even_and_saturates() {
        // Every finite f16 survives the round trip.
        for h in 0u16..=0xFFFF {
            let exp = (h >> 10) & 0x1F;
            if exp == 0x1F {
                continue;
            }
            assert_eq!(f32_to_f16_rne(f16_to_f32(h)), h, "{h:#06x}");
        }
        // Halfway between 1.0 and the next f16 rounds to even (down); just past it rounds up.
        let one = f16_to_f32(0x3C00);
        let next = f16_to_f32(0x3C01);
        let mid = (one + next) / 2.0;
        assert_eq!(f32_to_f16_rne(mid), 0x3C00);
        assert_eq!(f32_to_f16_rne(f32::from_bits(mid.to_bits() + 1)), 0x3C01);
        let mid_up = (next + f16_to_f32(0x3C02)) / 2.0;
        assert_eq!(f32_to_f16_rne(mid_up), 0x3C02);
        // Saturation, infinities, NaN, signed zero and underflow.
        assert_eq!(f32_to_f16_rne(1.0e6), 0x7BFF);
        assert_eq!(f32_to_f16_rne(-1.0e6), 0xFBFF);
        assert_eq!(f32_to_f16_rne(65520.0), 0x7BFF);
        assert_eq!(f32_to_f16_rne(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_rne(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16_rne(f32::NAN)).is_nan());
        assert_eq!(f32_to_f16_rne(-0.0), 0x8000);
        assert_eq!(f32_to_f16_rne(1.0e-10), 0);
        // Relative error of normal values is at most 2^-11.
        let mut rng = Rng(9);
        for _ in 0..10_000 {
            let x = rng.f() * 1000.0;
            if x.abs() < 1.0e-4 {
                continue;
            }
            let y = f16_to_f32(f32_to_f16_rne(x));
            assert!(((y - x) / x).abs() <= 1.0 / 2048.0 + 1e-7, "{x} -> {y}");
        }
    }

    #[test]
    fn f16_kv_cache_halves_memory_keeps_logits_close_and_f32_stays_exact() {
        let (m, _) = load_tiny();
        let be = CpuSwarBackend;
        let ids = [5usize, 17, 33, 2, 64, 90, 11, 40];
        for path in [Path::Reference, Path::Optimized(&be)] {
            let mut c32 = m.new_cache_with(ids.len(), KvFormat::F32).unwrap();
            let mut c16 = m.new_cache_with(ids.len(), KvFormat::F16).unwrap();
            let mut d = m.new_cache(ids.len()).unwrap();
            assert_eq!(c16.format(), KvFormat::F16);
            assert_eq!(c16.own_bytes() * 2, c32.own_bytes());
            for t in ids {
                let a = m.forward(t, &mut c32, path).unwrap();
                let b = m.forward(t, &mut c16, path).unwrap();
                let e = m.forward(t, &mut d, path).unwrap();
                assert_eq!(a, e, "F32 is the default and exact");
                let scale = a.iter().fold(0f32, |x, v| x.max(v.abs()));
                let max_err = a
                    .iter()
                    .zip(&b)
                    .fold(0f32, |x, (p, q)| x.max((p - q).abs()));
                // Same tolerance as the other tiny-model checks (random weights amplify noise).
                assert!(max_err <= 0.05 * scale, "{max_err} vs scale {scale}");
                assert!(b.iter().all(|v| v.is_finite()));
            }
            // A fork keeps the prefix's format, and prefill works on it.
            let shared = Arc::new(c16);
            let mut f = KvCache::fork(&shared, 2).unwrap();
            assert_eq!(f.format(), KvFormat::F16);
            m.prefill(&[1, 2], &mut f, path, None).unwrap();
        }
    }

    #[test]
    fn load_streaming_never_loads_streamed_tensors_and_is_bit_exact() {
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let mut r = Cursor::new(bytes.clone());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let resident = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let all = Streaming {
            embedding: true,
            layers: true,
            head: true,
        };
        let disk = Qwen2Model::load_streaming(&g, Cursor::new(bytes.clone()), &lim, all).unwrap();
        assert!(disk.embedding_on_disk());
        let layer_bytes = 2 * (64 * 64 * 2 + 32 * 64 * 2 + 128 * 64 * 3) / 32 * 18;
        assert_eq!(
            disk.resident_bytes(),
            resident.resident_bytes() - layer_bytes - 96 * 64 / 32 * 18 - 96 * 64 / 32 * 34
        );
        let only_layers = Streaming {
            embedding: false,
            layers: true,
            head: false,
        };
        let half =
            Qwen2Model::load_streaming(&g, Cursor::new(bytes.clone()), &lim, only_layers).unwrap();
        assert!(!half.embedding_on_disk());
        let none =
            Qwen2Model::load_streaming(&g, Cursor::new(bytes), &lim, Streaming::default()).unwrap();
        assert_eq!(none.resident_bytes(), resident.resident_bytes());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let be = CpuSwarBackend;
        for path in [Path::Reference, Path::Optimized(&be)] {
            let mut cs: Vec<KvCache> = (0..4).map(|_| resident.new_cache(6).unwrap()).collect();
            for t in [3usize, 95, 0] {
                let a = resident.forward(t, &mut cs[0], path).unwrap();
                for (mdl, c) in [&disk, &half, &none].into_iter().zip(&mut cs[1..]) {
                    assert_eq!(bits(&a), bits(&mdl.forward(t, c, path).unwrap()));
                }
            }
            let a = resident.prefill(&[7, 8], &mut cs[0], path, None).unwrap();
            let b = disk.prefill(&[7, 8], &mut cs[1], path, None).unwrap();
            assert_eq!(bits(&a), bits(&b));
            // Several heads at once through the blocked head, with and without the pool.
            let (r, d) = cs.split_at_mut(1);
            let (mut x, mut y) = (resident.new_cache(2).unwrap(), disk.new_cache(2).unwrap());
            let a = resident
                .decode_batch(&[5, 6], &mut [&mut r[0], &mut x], path, None)
                .unwrap();
            let b = with_pool(2, |pool| {
                disk.decode_batch(&[5, 6], &mut [&mut d[0], &mut y], path, Some(pool))
            })
            .unwrap();
            assert_eq!(bits(&a[0]), bits(&b[0]));
            assert_eq!(bits(&a[1]), bits(&b[1]));
        }
        // A source too short for the tensors fails at use, not at load.
        let mut r = Cursor::new(tiny_model());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let cut = r.into_inner()[..g.data_offset as usize].to_vec();
        let short = Qwen2Model::load_streaming(&g, Cursor::new(cut), &lim, all);
        assert!(short.is_err(), "norms and head are still read at load");
    }

    #[test]
    fn a_read_error_in_the_middle_of_a_pass_is_returned() {
        /// Fail selected reads once armed.
        struct Breaks {
            inner: Cursor<Vec<u8>>,
            from: u64,
            min_bytes: usize,
            armed: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Read for Breaks {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.armed.load(std::sync::atomic::Ordering::SeqCst)
                    && self.inner.position() >= self.from
                    && buf.len() >= self.min_bytes
                {
                    return Err(std::io::Error::other("disk gone"));
                }
                self.inner.read(buf)
            }
        }
        impl Seek for Breaks {
            fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(p)
            }
        }
        let bytes = tiny_model();
        let lim = GgufLimits::default();
        let g = GgufFile::read_header(&mut Cursor::new(bytes.clone()), &lim).unwrap();
        let all = Streaming {
            embedding: true,
            layers: true,
            head: true,
        };
        for name in [
            "blk.0.attn_k.weight",
            "blk.1.ffn_up.weight",
            "output.weight",
        ] {
            let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let src = Breaks {
                inner: Cursor::new(bytes.clone()),
                from: g.data_offset + g.tensor(name).unwrap().offset,
                min_bytes: 0,
                armed: Arc::clone(&armed),
            };
            let m = Qwen2Model::load_streaming(&g, src, &lim, all).unwrap();
            let mut c = m.new_cache(4).unwrap();
            m.forward(3, &mut c, Path::Reference).unwrap();
            armed.store(true, std::sync::atomic::Ordering::SeqCst);
            assert!(m.forward(4, &mut c, Path::Reference).is_err(), "{name}");
            assert!(
                m.prefill(&[4, 5], &mut c, Path::Reference, None).is_err(),
                "{name}"
            );
            assert_eq!(c.len, 1, "a failed pass must not advance the cache");
        }

        // Block reads for logits succeed, but the probe reads the entire head.
        let head = g.tensor("output.weight").unwrap();
        let src = Breaks {
            inner: Cursor::new(bytes),
            from: g.data_offset + head.offset,
            min_bytes: head.n_bytes.unwrap() as usize,
            armed: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        };
        let m = Qwen2Model::load_streaming(&g, src, &lim, all).unwrap();
        let mut c = m.new_cache(2).unwrap();
        m.forward(3, &mut c, Path::Reference).unwrap();
        let mut probe = Probe::new(&CpuSwarBackend);
        assert!(
            m.forward_probed(4, &mut c, Path::Reference, &mut probe)
                .is_err()
        );
        assert_eq!(c.len, 1);
        m.forward(4, &mut c, Path::Reference).unwrap();
    }

    #[test]
    fn a_packed_model_gives_the_same_logits() {
        let lim = GgufLimits::default();
        let mut r = Cursor::new(tiny_model());
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let plain = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let mut m = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        m.pack();
        assert_eq!(m.resident_bytes(), plain.resident_bytes());
        let swar = CpuSwarBackend;
        for path in [Path::Reference, Path::Optimized(&swar), Path::Mixed(&swar)] {
            let (mut a, mut b) = (plain.new_cache(8).unwrap(), m.new_cache(8).unwrap());
            for t in [3, 1, 7] {
                assert_eq!(
                    plain.forward(t, &mut a, path).unwrap(),
                    m.forward(t, &mut b, path).unwrap()
                );
            }
            with_pool(3, |pool| {
                assert_eq!(
                    plain.prefill(&[2, 5, 4], &mut a, path, Some(pool)).unwrap(),
                    m.prefill(&[2, 5, 4], &mut b, path, Some(pool)).unwrap()
                );
            });
        }
    }

    #[test]
    fn a_layer_count_without_tensors_is_refused_before_reserving() {
        let lim = GgufLimits::default();
        let mut r = Cursor::new(tiny_model());
        let mut g = GgufFile::read_header(&mut r, &lim).unwrap();
        for (k, v) in &mut g.metadata {
            if k == "qwen2.block_count" {
                *v = GgufValue::U64(u64::MAX / 2);
            }
        }
        let e = Qwen2Model::load(&g, &mut r, &lim).err().unwrap();
        assert!(e.contains("layers but only"), "{e}");
    }

    /// Loads the real model (`streamed`: embedding and layer matrices left in the file), decodes
    /// "The capital of France is" + 16 greedy tokens on the optimized path with the pool, and
    /// returns (tokens, tok/s, VmHWM KiB). Meant to run alone in its own process, so VmHWM is the
    /// peak of this mode only.
    fn peak_rss_run(streamed: bool) -> Option<(Vec<usize>, f64, Option<u64>)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let path = root.join("models/real.gguf");
        let file = std::fs::File::open(&path).ok()?;
        let lim = GgufLimits::default();
        let mut r = std::io::BufReader::new(file);
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let m = if streamed {
            let all = Streaming {
                embedding: true,
                layers: true,
                head: true,
            };
            Qwen2Model::load_streaming(&g, std::fs::File::open(&path).unwrap(), &lim, all).unwrap()
        } else {
            Qwen2Model::load(&g, &mut r, &lim).unwrap()
        };
        // Neither the model nor the tokenizer borrows the header: free its metadata arrays
        // (the vocabulary and merges as GGUF values) before measuring.
        drop(r);
        drop(g);
        let backend = CpuSwarBackend;
        let ids = tok.encode("The capital of France is").unwrap();
        let n_new = 16;
        let (out, tps) = with_pool(0, |pool| {
            let path = Path::Optimized(&backend);
            let mut c = m.new_cache(ids.len() + n_new).unwrap();
            let t0 = std::time::Instant::now();
            let mut l = m.prefill(&ids, &mut c, path, Some(pool)).unwrap();
            let mut out = Vec::new();
            for _ in 0..n_new {
                let t = argmax(&l);
                out.push(t);
                if out.len() < n_new {
                    l = m.forward_pooled(t, &mut c, path, pool).unwrap();
                }
            }
            (out, (ids.len() + n_new) as f64 / t0.elapsed().as_secs_f64())
        });
        Some((out, tps, vm_hwm_kib()))
    }

    /// Run alone: `cargo test --release -- --ignored --exact qwen2::tests::peak_rss_resident_real`.
    #[test]
    #[ignore = "needs models/real.gguf; run in its own process"]
    fn peak_rss_resident_real() {
        let Some((out, tps, hwm)) = peak_rss_run(false) else {
            println!("models/real.gguf not found; skipping");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ids: Vec<String> = out.iter().map(|t| t.to_string()).collect();
        let line = format!("{}\t{tps:.3}\t{}\n", hwm.unwrap_or(0), ids.join(" "));
        std::fs::write(root.join("peak_rss_resident.tsv"), line).unwrap();
        println!("resident: VmHWM {hwm:?} KiB, {tps:.2} tok/s");
    }

    /// Run alone, after [`peak_rss_resident_real`]; appends a section to the report.
    #[test]
    #[ignore = "needs models/real.gguf; run in its own process"]
    fn peak_rss_streamed_real() {
        let Some((out, tps, hwm)) = peak_rss_run(true) else {
            println!("models/real.gguf not found; skipping");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let saved = std::fs::read_to_string(root.join("peak_rss_resident.tsv")).unwrap();
        let mut f = saved.trim_end().split('\t');
        let r_hwm: u64 = f.next().unwrap().parse().unwrap();
        let r_tps: f64 = f.next().unwrap().parse().unwrap();
        let r_out: Vec<usize> = f
            .next()
            .unwrap()
            .split(' ')
            .map(|t| t.parse().unwrap())
            .collect();
        assert_eq!(r_out, out, "streamed weights must decode the same tokens");
        let mib = |k: u64| k as f64 / 1024.0;
        let s_hwm = hwm.unwrap_or(0);
        let section = format!(
            "\n## Peak RSS of a whole process: weights in RAM vs left in the file (each mode in its own process, page cache warm)\n\n\
             Decodes \"The capital of France is\" + 16 greedy tokens (optimized path, pool, prompt prefilled in one batch).\n\n\
             | Mode | Peak RSS (VmHWM) | tok/s |\n|---|---|---|\n\
             | Weights loaded into RAM | {:.0} MiB | {r_tps:.2} |\n\
             | Embedding and layer matrices read from the file (`load_streaming`) | {:.0} MiB ({:.0} MiB less) | {tps:.2} |\n\
             | Same tokens | {} | |\n",
            mib(r_hwm),
            mib(s_hwm),
            mib(r_hwm.saturating_sub(s_hwm)),
            r_out == out,
        );
        println!("{section}");
        let report =
            std::fs::read_to_string(root.join("tensor_benchmark_report.md")).unwrap_or_default();
        std::fs::write(root.join("tensor_benchmark_report.md"), report + &section).unwrap();
    }

    #[test]
    fn decode_batch_is_bit_exact_with_each_sequence_alone() {
        let (m, _) = load_tiny();
        let be = CpuSwarBackend;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let prompts: [&[usize]; 3] = [&[5, 17, 33], &[2], &[64, 90, 11, 40, 1]];
        for path in [Path::Reference, Path::Optimized(&be), Path::Mixed(&be)] {
            let mut alone: Vec<KvCache> = prompts.iter().map(|_| m.new_cache(9).unwrap()).collect();
            let mut batch: Vec<KvCache> = prompts.iter().map(|_| m.new_cache(9).unwrap()).collect();
            for (i, pr) in prompts.iter().enumerate() {
                m.prefill(pr, &mut alone[i], path, None).unwrap();
                m.prefill(pr, &mut batch[i], path, None).unwrap();
            }
            for step in 0..3usize {
                let toks: Vec<usize> = (0..3).map(|i| (step * 31 + i * 7 + 3) % 96).collect();
                let expect: Vec<Vec<f32>> = toks
                    .iter()
                    .zip(alone.iter_mut())
                    .map(|(t, c)| m.forward(*t, c, path).unwrap())
                    .collect();
                let mut refs: Vec<&mut KvCache> = batch.iter_mut().collect();
                let got = if step == 1 {
                    with_pool(3, |pool| m.decode_batch(&toks, &mut refs, path, Some(pool)))
                } else {
                    m.decode_batch(&toks, &mut refs, path, None)
                }
                .unwrap();
                for (a, b) in expect.iter().zip(&got) {
                    assert_eq!(bits(a), bits(b));
                }
            }
            // Forks of one shared prefix decode together too.
            let shared = Arc::new({
                let mut c = m.new_cache(3).unwrap();
                m.prefill(&[8, 9, 10], &mut c, path, None).unwrap();
                c
            });
            let mut f: Vec<KvCache> = (0..2).map(|_| KvCache::fork(&shared, 1).unwrap()).collect();
            let mut refs: Vec<&mut KvCache> = f.iter_mut().collect();
            let got = m.decode_batch(&[1, 2], &mut refs, path, None).unwrap();
            let mut solo = m.new_cache(4).unwrap();
            m.prefill(&[8, 9, 10], &mut solo, path, None).unwrap();
            assert_eq!(bits(&got[1]), bits(&m.forward(2, &mut solo, path).unwrap()));
            // Full caches and mismatched lengths are errors.
            let mut refs: Vec<&mut KvCache> = f.iter_mut().collect();
            assert!(m.decode_batch(&[1, 2], &mut refs, path, None).is_err());
            assert!(m.decode_batch(&[1], &mut refs, path, None).is_err());
            assert!(m.decode_batch(&[], &mut [], path, None).is_err());
        }
    }

    /// Real model run: `models/real.gguf` (Qwen2.5-0.5B-Instruct Q4_0) in the workspace root.
    /// Writes `tensor_benchmark_report.md` there. Skips when the file is absent.
    #[test]
    #[ignore = "needs models/real.gguf"]
    fn real_qwen2_greedy_parity_report() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(file) = std::fs::File::open(root.join("models/real.gguf")) else {
            println!("models/real.gguf not found; skipping");
            return;
        };
        let lim = GgufLimits::default();
        let mut r = std::io::BufReader::new(file);
        let t_load = std::time::Instant::now();
        let g = GgufFile::read_header(&mut r, &lim).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let m = Qwen2Model::load(&g, &mut r, &lim).unwrap();
        let load_secs = t_load.elapsed().as_secs_f64();
        let prompts = [
            "The capital of France is",
            "The largest planet in the solar system is",
            "Water boils at a temperature of",
            "The quick brown fox jumps over the",
            "In mathematics, the square root of sixteen is",
            "The chemical symbol for gold is",
            "Monday, Tuesday, Wednesday,",
            "One, two, three, four,",
            "The author of Don Quixote is",
            "Rust is a programming language that",
            "The capital of Japan is",
            "The speed of light in a vacuum is about",
            "Photosynthesis is the process by which",
            "The Great Wall of China was built to",
            "A triangle has three sides, and a square has",
            "The opposite of hot is",
            "January, February, March,",
            "The first president of the United States was",
            "The human heart has four",
            "An apple a day keeps the",
            "Python is a programming language created by",
            "The tallest mountain in the world is",
            "The currency of the United Kingdom is the",
            "Ice melts when the temperature rises above",
            "The Pacific Ocean is the",
            "Shakespeare wrote the play",
            "The boiling point of water in Fahrenheit is",
            "A computer program is a set of",
            "The moon orbits the",
            "Two plus two equals",
            "The main ingredient in guacamole is",
            "The longest river in Africa is the",
            "Gravity is the force that",
            "The red planet is",
            "In the morning, many people drink",
            "The Mona Lisa was painted by",
            "A year has twelve",
            "The smallest prime number is",
            "Electric cars are powered by",
            "The Amazon rainforest is located in",
            "Bees make honey from",
            "The freezing point of water is",
            "The internet allows people to",
            "Mount Everest is located in the",
            "A dictionary is a book that",
            "The sun rises in the",
            "Dogs are known as man's best",
            "The periodic table organizes",
            "Soccer is played with a",
            "The Eiffel Tower is in",
        ];
        let n_new = 16usize;
        let backend = CpuSwarBackend;
        let (mut pos, mut hits, mut err, mut nr, mut no, mut rs, mut os, mut ptoks) =
            (0usize, 0usize, 0f32, 0f64, 0f64, 0f64, 0f64, 0usize);
        let mut rows = String::new();
        let mut first = String::new();
        let (mut mix_hits, mut mix_nll, mut mix_secs) = (0usize, 0f64, 0f64);
        let mut miss_margins: Vec<f32> = Vec::new();
        // Information only, not the goal: the 0.25-logit threshold was chosen on 26 Dec 2026,
        // after seeing that all 16 mismatches of a 1068-position run had margins below 0.184.
        const TIE_MARGIN: f32 = 0.25;
        let (mut clear_pos, mut clear_hits) = (0usize, 0usize);
        let (mut seq_tsv, mut steps_tsv) = (String::new(), String::new());
        let mut kept: Vec<(Vec<usize>, Vec<StepRecord>)> = Vec::new();
        for (i, text) in prompts.iter().enumerate() {
            let ids = tok.encode(text).unwrap();
            ptoks += ids.len();
            let (cont, mut runs) = greedy_parity_paths(
                &m,
                &ids,
                n_new,
                &[Path::Optimized(&backend), Path::Mixed(&backend)],
            )
            .unwrap();
            let (mp, _) = runs.pop().unwrap();
            let (p, steps) = runs.pop().unwrap();
            for st in steps.iter().filter(|st| st.ref_argmax != st.opt_argmax) {
                miss_margins.push(st.ref_margin);
            }
            for st in steps.iter().filter(|st| st.ref_margin >= TIE_MARGIN) {
                clear_pos += 1;
                clear_hits += usize::from(st.ref_argmax == st.opt_argmax);
            }
            mix_hits += mp.argmax_matches;
            mix_nll += mp.nll_opt;
            mix_secs += mp.opt_secs;
            kept.push((ids.iter().chain(&cont).copied().collect(), steps.clone()));
            let all: Vec<String> = ids.iter().chain(&cont).map(|t| t.to_string()).collect();
            seq_tsv.push_str(&format!("{i}\t{text}\t{}\n", all.join(" ")));
            for (k, st) in steps.iter().enumerate() {
                steps_tsv.push_str(&format!(
                    "{i}\t{k}\t{}\t{}\t{:.9}\t{:.9}\n",
                    st.ref_argmax, st.opt_argmax, st.nll_ref, st.nll_opt
                ));
            }
            let out = tok.decode(&cont).replace('\n', " ").replace('|', "/");
            if i == 0 {
                first = out.clone();
            }
            rows.push_str(&format!(
                "| {text} | {out} | {}/{} |\n",
                p.argmax_matches, p.positions
            ));
            println!(
                "[{i}] {text} -> {out:?} parity {}/{} max_err {:.4}",
                p.argmax_matches, p.positions, p.max_logit_abs_err
            );
            pos += p.positions;
            hits += p.argmax_matches;
            err = err.max(p.max_logit_abs_err);
            nr += p.nll_ref;
            no += p.nll_opt;
            rs += p.ref_secs;
            os += p.opt_secs;
        }
        // Diagnostics on the first five full sequences: per-site quantization error on the
        // reference activations, and residual-stream drift between the two paths per block.
        let mut probe_ref = Probe::new(&backend);
        let mut drift_sum = vec![0f64; 2 * m.cfg.n_layer];
        let mut drift_max = vec![0f64; 2 * m.cfg.n_layer];
        let mut drift_n = 0usize;
        for line in seq_tsv.lines().take(5) {
            let ids: Vec<usize> = line
                .split('\t')
                .nth(2)
                .unwrap()
                .split(' ')
                .map(|t| t.parse().unwrap())
                .collect();
            let mut probe_opt = Probe::new(&backend);
            let (mut cr, mut co) = (
                m.new_cache(ids.len()).unwrap(),
                m.new_cache(ids.len()).unwrap(),
            );
            let start = probe_ref.residuals.len();
            for t in &ids {
                m.forward_probed(*t, &mut cr, Path::Reference, &mut probe_ref)
                    .unwrap();
                m.forward_probed(*t, &mut co, Path::Optimized(&backend), &mut probe_opt)
                    .unwrap();
            }
            for (k, (a, b)) in probe_ref.residuals[start..]
                .iter()
                .zip(&probe_opt.residuals)
                .enumerate()
            {
                let num: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                    .sum();
                let den: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
                let rel = (num / den.max(1e-30)).sqrt();
                let block = k % (2 * m.cfg.n_layer);
                drift_sum[block] += rel;
                drift_max[block] = drift_max[block].max(rel);
                if block == 0 {
                    drift_n += 1;
                }
            }
        }
        // A/B in the same run: the first 5 sequences on the optimized path, threads spawned per
        // matmul vs the persistent pool.
        let ab_seqs: Vec<Vec<usize>> = seq_tsv
            .lines()
            .take(5)
            .map(|line| {
                line.split('\t')
                    .nth(2)
                    .unwrap()
                    .split(' ')
                    .map(|t| t.parse().unwrap())
                    .collect()
            })
            .collect();
        let ab_tokens: usize = ab_seqs.iter().map(Vec::len).sum();
        let t_spawn = std::time::Instant::now();
        for ids in &ab_seqs {
            let mut c = m.new_cache(ids.len()).unwrap();
            for t in ids {
                m.forward(*t, &mut c, Path::Optimized(&backend)).unwrap();
            }
        }
        let spawn_tps = ab_tokens as f64 / t_spawn.elapsed().as_secs_f64();
        let pool_tps = with_pool(0, |pool| {
            let t_pool = std::time::Instant::now();
            for ids in &ab_seqs {
                let mut c = m.new_cache(ids.len()).unwrap();
                for t in ids {
                    m.forward_pooled(*t, &mut c, Path::Optimized(&backend), pool)
                        .unwrap();
                }
            }
            ab_tokens as f64 / t_pool.elapsed().as_secs_f64()
        });
        let ab = format!(
            "\n## Threads: spawned per matmul vs persistent pool (same run, {ab_tokens} tokens)\n\n\
             | Optimized path | tok/s |\n|---|---|\n\
             | Threads spawned per matmul | {spawn_tps:.2} |\n\
             | Persistent pool | {pool_tps:.2} ({:+.1}%) |\n",
            100.0 * (pool_tps / spawn_tps - 1.0)
        );
        println!("{ab}");
        // Prefill A/B in the same run: every prompt joined into one long prompt, optimized path
        // on the pool, one token per step vs batches of 64 tokens. Final logits must match bit
        // for bit.
        let long_ids = tok.encode(&prompts.join(" ")).unwrap();
        let (step_tps, batch_tps, same_logits) = with_pool(0, |pool| {
            let path = Path::Optimized(&backend);
            let mut c1 = m.new_cache(long_ids.len()).unwrap();
            let t1 = std::time::Instant::now();
            let mut last1 = Vec::new();
            for t in &long_ids {
                last1 = m.forward_pooled(*t, &mut c1, path, pool).unwrap();
            }
            let step_tps = long_ids.len() as f64 / t1.elapsed().as_secs_f64();
            let mut c2 = m.new_cache(long_ids.len()).unwrap();
            let t2 = std::time::Instant::now();
            let mut last2 = Vec::new();
            for chunk in long_ids.chunks(64) {
                last2 = m.prefill(chunk, &mut c2, path, Some(pool)).unwrap();
            }
            let batch_tps = long_ids.len() as f64 / t2.elapsed().as_secs_f64();
            let same = last1
                .iter()
                .zip(&last2)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            (step_tps, batch_tps, same)
        });
        assert!(
            same_logits,
            "batched prefill must match token-by-token logits bit for bit"
        );
        let weight_mib = m.resident_bytes() as f64 / (1024.0 * 1024.0);
        let prefill = format!(
            "\n## Prefill: one token per step vs batches of 64 (same run, {} prompt tokens, optimized path, pool)\n\n\
             | Mode | tok/s | Weight MiB read per prompt token |\n|---|---|---|\n\
             | One token per step | {step_tps:.2} | {weight_mib:.1} |\n\
             | Batches of 64 | {batch_tps:.2} ({:+.1}%) | {:.1} |\n\
             | Final logits bit-identical | {same_logits} | |\n",
            long_ids.len(),
            100.0 * (batch_tps / step_tps - 1.0),
            weight_mib / long_ids.len().min(64) as f64,
        );
        println!("{prefill}");
        let mut sites = String::new();
        for (i, name) in PROBE_SITES.iter().enumerate() {
            let rel = (probe_ref.site_err2[i] / probe_ref.site_ref2[i].max(1e-30)).sqrt();
            sites.push_str(&format!("| {name} | {:.3}% |\n", rel * 100.0));
        }
        let mut drift = String::new();
        for l in 0..m.cfg.n_layer {
            drift.push_str(&format!(
                "| {l} | {:.3}% / {:.3}% | {:.3}% / {:.3}% |\n",
                100.0 * drift_sum[2 * l] / drift_n.max(1) as f64,
                100.0 * drift_max[2 * l],
                100.0 * drift_sum[2 * l + 1] / drift_n.max(1) as f64,
                100.0 * drift_max[2 * l + 1],
            ));
        }
        let diagnostics = format!(
            "\n## Where the optimized path drifts (first 5 sequences, {drift_n} positions)\n\n\
             Relative L2 error of each matmul when it gets the same reference input (optimized `Q8_0` activations vs `f32`):\n\n\
             | Site | Relative error |\n|---|---|\n{sites}\n\
             Relative L2 drift of the residual stream between the paths, mean / max over positions:\n\n\
             | Layer | After attention | After FFN |\n|---|---|---|\n{drift}"
        );
        println!("{diagnostics}");
        std::fs::write(root.join("qwen2_sequences.tsv"), &seq_tsv).unwrap();
        std::fs::write(root.join("qwen2_steps.tsv"), &steps_tsv).unwrap();
        let (ppl_ref, ppl_opt) = ((nr / pos as f64).exp(), (no / pos as f64).exp());
        let pct = 100.0 * hits as f64 / pos as f64;
        let hwm = vm_hwm_kib().map_or("n/a".to_string(), |k| format!("{:.0}", k as f64 / 1024.0));
        let report = format!(
            "# Tensor benchmark report — Qwen2.5-0.5B-Instruct Q4_0 (CPU CI)\n\n\
             Reference: the same runner with weights dequantized row by row and `f32` activations, \
             accumulated in `f64`. Optimized: `Q8_0` activations and the `CpuSwarBackend` `Q4_0 × Q8_0` kernel. \
             Teacher-forced over each reference greedy continuation (`temperature = 0.0`).\n\n\
             | Metric | Value |\n|---|---|\n\
             | Prompts × new tokens | {} × {n_new} |\n\
             | Positions compared | {pos} |\n\
             | Greedy next-token parity | {hits}/{pos} ({pct:.2}%) |\n\
             | Mismatches where the reference top-1/top-2 margin was < 0.25 / < 1.0 logit | {} / {} of {} (largest margin {:.3}) |\n\
             | Info only (not the goal): parity where the reference margin is ≥ 0.25 logit, a threshold chosen after seeing the mismatches | {clear_hits}/{clear_pos} ({:.2}%) |\n\
             | Max logit abs error | {err:.4} |\n\
             | Perplexity (reference / optimized) | {ppl_ref:.4} / {ppl_opt:.4} |\n\
             | ppl_delta | {:.4} |\n\
             | Reference tok/s | {:.2} |\n\
             | Optimized tok/s (prefill and decode, one token per step) | {:.2} |\n\
             | Prompt tokens | {ptoks} |\n\
             | Weights resident | {:.1} MiB |\n\
             | Peak RSS (VmHWM, test process) | {hwm} MiB |\n\
             | Load time | {load_secs:.2} s |\n\
             | Threads | {} |\n\n\
             | Prompt | Reference continuation | Parity |\n|---|---|---|\n{rows}\n\
             The llama.cpp comparison is appended below by its own CI step. Not covered yet: \
             `I2_S`/BitNet weights, MoE expert offloading and a smaller KV cache format.\n",
            prompts.len(),
            miss_margins.iter().filter(|m| **m < 0.25).count(),
            miss_margins.iter().filter(|m| **m < 1.0).count(),
            miss_margins.len(),
            miss_margins.iter().fold(0f32, |a, m| a.max(*m)),
            100.0 * clear_hits as f64 / clear_pos.max(1) as f64,
            (ppl_opt - ppl_ref).abs(),
            pos as f64 / rs.max(1e-9),
            pos as f64 / os.max(1e-9),
            m.resident_bytes() as f64 / (1024.0 * 1024.0),
            std::thread::available_parallelism().map_or(1, |t| t.get()),
        );
        let ppl_mix = (mix_nll / pos as f64).exp();
        let mixed = format!(
            "\n## Mixed precision: `attn_output` input kept in `f32`\n\n\
             | Metric | Value |\n|---|---|\n\
             | Greedy next-token parity vs f64 reference | {mix_hits}/{pos} ({:.2}%) |\n\
             | Perplexity (mixed) | {ppl_mix:.4} |\n\
             | ppl_delta vs f64 reference | {:.4} |\n\
             | tok/s (mixed) | {:.2} |\n",
            100.0 * mix_hits as f64 / pos as f64,
            (ppl_mix - ppl_ref).abs(),
            pos as f64 / mix_secs.max(1e-9),
        );
        println!("{mixed}");
        // Token embedding read from the file per token, same run. Lossless, so the logits of the
        // A/B sequences must match bit for bit; resident weights and VmRSS drop by the table.
        let vm_rss_kib = || -> Option<u64> {
            let s = std::fs::read_to_string("/proc/self/status").ok()?;
            let line = s.lines().find(|l| l.starts_with("VmRSS:"))?;
            line.split_whitespace().nth(1)?.parse().ok()
        };
        let run_ab = |m: &Qwen2Model| -> (u64, f64) {
            with_pool(0, |pool| {
                let path = Path::Optimized(&backend);
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                let t0 = std::time::Instant::now();
                for ids in &ab_seqs {
                    let mut c = m.new_cache(ids.len()).unwrap();
                    for t in ids {
                        for v in m.forward_pooled(*t, &mut c, path, pool).unwrap() {
                            hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                }
                (hash, ab_tokens as f64 / t0.elapsed().as_secs_f64())
            })
        };
        let (w_before, rss_before) = (m.resident_bytes(), vm_rss_kib());
        let (hash_res, tps_res) = run_ab(&m);
        let mut m = m;
        let freed = m
            .stream_embedding(
                &g,
                std::fs::File::open(root.join("models/real.gguf")).unwrap(),
            )
            .unwrap();
        let rss_after = vm_rss_kib();
        let (hash_disk, tps_disk) = run_ab(&m);
        assert_eq!(
            hash_res, hash_disk,
            "embedding on disk must give bit-identical logits"
        );
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        let kmib =
            |k: Option<u64>| k.map_or("n/a".to_string(), |k| format!("{:.0}", k as f64 / 1024.0));
        let embd_section = format!(
            "\n## Token embedding kept in the file (same run, {ab_tokens} tokens, optimized path, pool)\n\n\
             | Metric | In RAM | Read per token from the file |\n|---|---|---|\n\
             | Weights resident | {:.1} MiB | {:.1} MiB (−{:.1} MiB) |\n\
             | VmRSS of the test process | {} MiB | {} MiB |\n\
             | Decode tok/s | {tps_res:.2} | {tps_disk:.2} |\n\
             | Logits bit-identical | | {} |\n",
            mib(w_before),
            mib(m.resident_bytes()),
            mib(freed),
            kmib(rss_before),
            kmib(rss_after),
            hash_res == hash_disk,
        );
        println!("{embd_section}");
        // Shared prompt prefix, same run: N sequences continue one long prompt. Private caches
        // each prefill the prompt and keep their own copy; forks of one shared cache prefill it
        // once and keep only their tails; the last mode also decodes the N tails together, one
        // batched step for all of them. Lossless: tail logits must match bit for bit.
        let plen = long_ids.len().min(128);
        let prefix_ids = &long_ids[..plen];
        let tl = ab_seqs
            .iter()
            .take(4)
            .map(Vec::len)
            .min()
            .unwrap_or(0)
            .min(8);
        let tails: Vec<&[usize]> = ab_seqs.iter().take(4).map(|s| &s[..tl]).collect();
        let tail_tokens = tl * tails.len();
        let fnv = |h: &mut u64, v: &[f32]| {
            for x in v {
                *h = (*h ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3);
            }
        };
        let seed = 0xcbf2_9ce4_8422_2325u64;
        let (priv_h, priv_bytes, priv_secs, sh_h, sh_bytes, sh_secs, bt_h, bt_secs) =
            with_pool(0, |pool| {
                let path = Path::Optimized(&backend);
                let t0 = std::time::Instant::now();
                let (mut ph, mut pb) = (vec![seed; tails.len()], 0usize);
                for (i, tail) in tails.iter().enumerate() {
                    let mut c = m.new_cache(plen + tl).unwrap();
                    for chunk in prefix_ids.chunks(64) {
                        m.prefill(chunk, &mut c, path, Some(pool)).unwrap();
                    }
                    for t in *tail {
                        fnv(
                            &mut ph[i],
                            &m.forward_pooled(*t, &mut c, path, pool).unwrap(),
                        );
                    }
                    pb += c.own_bytes();
                }
                let ps = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let mut shared = m.new_cache(plen).unwrap();
                for chunk in prefix_ids.chunks(64) {
                    m.prefill(chunk, &mut shared, path, Some(pool)).unwrap();
                }
                let shared = Arc::new(shared);
                let prefill_secs = t1.elapsed().as_secs_f64();
                let (mut sh, mut sb) = (vec![seed; tails.len()], shared.own_bytes());
                for (i, tail) in tails.iter().enumerate() {
                    let mut c = KvCache::fork(&shared, tl).unwrap();
                    for t in *tail {
                        fnv(
                            &mut sh[i],
                            &m.forward_pooled(*t, &mut c, path, pool).unwrap(),
                        );
                    }
                    sb += c.own_bytes();
                }
                let ss = t1.elapsed().as_secs_f64();
                let t2 = std::time::Instant::now();
                let mut forks: Vec<KvCache> = tails
                    .iter()
                    .map(|_| KvCache::fork(&shared, tl).unwrap())
                    .collect();
                let mut bh = vec![seed; tails.len()];
                for step in 0..tl {
                    let toks: Vec<usize> = tails.iter().map(|t| t[step]).collect();
                    let mut refs: Vec<&mut KvCache> = forks.iter_mut().collect();
                    let out = m.decode_batch(&toks, &mut refs, path, Some(pool)).unwrap();
                    for (i, l) in out.iter().enumerate() {
                        fnv(&mut bh[i], l);
                    }
                }
                let bs = prefill_secs + t2.elapsed().as_secs_f64();
                (ph, pb, ps, sh, sb, ss, bh, bs)
            });
        assert_eq!(
            priv_h, sh_h,
            "shared-prefix caches must give bit-identical logits"
        );
        assert_eq!(
            priv_h, bt_h,
            "batched decode must give bit-identical logits"
        );
        let prefix_section = format!(
            "\n## Shared prompt prefix in the KV cache (same run, {} sequences, {plen}-token prefix, {tail_tokens} tail tokens, optimized path, pool)\n\n\
             | Metric | Private caches | Shared prefix + private tails | Same, tails decoded together |\n|---|---|---|---|\n\
             | KV cache bytes | {:.2} MiB | {:.2} MiB ({:.1}× less) | same |\n\
             | Wall time (prefill + tails) | {priv_secs:.2} s | {sh_secs:.2} s | {bt_secs:.2} s |\n\
             | Tail logits bit-identical | | {} | {} |\n\
             KV per position for this model: {} bytes (f32, {} layers × K and V × {} values).\n",
            tails.len(),
            mib(priv_bytes),
            mib(sh_bytes),
            priv_bytes as f64 / sh_bytes.max(1) as f64,
            priv_h == sh_h,
            priv_h == bt_h,
            m.cfg.n_layer * 2 * m.cfg.n_kv_head * m.cfg.head_dim * 4,
            m.cfg.n_layer,
            m.cfg.n_kv_head * m.cfg.head_dim,
        );
        println!("{prefix_section}");
        // Optional lossy KV format, off by default: the same teacher-forced positions with the
        // optimized path and an f16 KV cache, against the f64 reference and the f32-KV run.
        let (kv_hits, kv_same, kv_nll, kv_pos, kv_secs) = with_pool(0, |pool| {
            let path = Path::Optimized(&backend);
            let (mut hits, mut same, mut nll_sum, mut n) = (0usize, 0usize, 0f64, 0usize);
            let t0 = std::time::Instant::now();
            for (seq, steps) in &kept {
                let mut c = m.new_cache_with(seq.len(), KvFormat::F16).unwrap();
                for (k, st) in steps.iter().enumerate() {
                    let l = m.forward_pooled(seq[k], &mut c, path, pool).unwrap();
                    let a = argmax(&l);
                    hits += usize::from(a == st.ref_argmax);
                    same += usize::from(a == st.opt_argmax);
                    nll_sum += nll(&l, seq[k + 1]);
                    n += 1;
                }
            }
            (hits, same, nll_sum, n, t0.elapsed().as_secs_f64())
        });
        let ppl_kv16 = (kv_nll / kv_pos.max(1) as f64).exp();
        let kv_pos_bytes = m.cfg.n_layer * 2 * m.cfg.n_kv_head * m.cfg.head_dim;
        let kv16_section = format!(
            "\n## Option, off by default: KV cache in f16 (lossy; same {kv_pos} positions, optimized path, pool)\n\n\
             | Metric | f32 KV (default) | f16 KV |\n|---|---|---|\n\
             | KV bytes per position | {} | {} |\n\
             | KV for a 32k-token context | {:.0} MiB | {:.0} MiB |\n\
             | Greedy parity vs f64 reference | {hits}/{pos} ({pct:.2}%) | {kv_hits}/{kv_pos} ({:.2}%) |\n\
             | Same argmax as the f32-KV optimized run | | {kv_same}/{kv_pos} ({:.2}%) |\n\
             | ppl_delta vs f64 reference | {:.4} | {:.4} |\n\
             | tok/s | {:.2} | {:.2} |\n",
            kv_pos_bytes * 4,
            kv_pos_bytes * 2,
            (kv_pos_bytes * 4 * 32768) as f64 / (1024.0 * 1024.0),
            (kv_pos_bytes * 2 * 32768) as f64 / (1024.0 * 1024.0),
            100.0 * kv_hits as f64 / kv_pos.max(1) as f64,
            100.0 * kv_same as f64 / kv_pos.max(1) as f64,
            (ppl_opt - ppl_ref).abs(),
            (ppl_kv16 - ppl_ref).abs(),
            pos as f64 / os.max(1e-9),
            kv_pos as f64 / kv_secs.max(1e-9),
        );
        println!("{kv16_section}");
        // Layer matrices read from the file per matmul, same run (the embedding is already in the
        // file). Lossless: the decode logits must equal the all-in-RAM run bit for bit. The file
        // is in the page cache here, so this measures the read and decode, not a disk.
        let largest = m
            .layers
            .iter()
            .flat_map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down])
            .map(Weight::resident_bytes)
            .max()
            .unwrap_or(0);
        let freed_w = m
            .stream_weights(
                &g,
                std::fs::File::open(root.join("models/real.gguf")).unwrap(),
            )
            .unwrap();
        let rss_w = vm_rss_kib();
        let (hash_w, tps_w) = run_ab(&m);
        assert_eq!(
            hash_res, hash_w,
            "weights on disk must give bit-identical logits"
        );
        let batch_w_tps = with_pool(0, |pool| {
            let mut c = m.new_cache(long_ids.len()).unwrap();
            let t0 = std::time::Instant::now();
            for chunk in long_ids.chunks(64) {
                m.prefill(chunk, &mut c, Path::Optimized(&backend), Some(pool))
                    .unwrap();
            }
            long_ids.len() as f64 / t0.elapsed().as_secs_f64()
        });
        let weights_section = format!(
            "\n## Layer matrices read from the file per matmul (same run, page cache warm)\n\n\
             | Metric | All in RAM | Embedding and layer matrices in the file |\n|---|---|---|\n\
             | Weights resident | {:.1} MiB | {:.1} MiB (layer matrices −{:.1} MiB; the largest one held during its matmul: {:.2} MiB) |\n\
             | VmRSS of the test process | {} MiB | {} MiB |\n\
             | Decode tok/s ({ab_tokens} tokens) | {tps_res:.2} | {tps_w:.2} |\n\
             | Prefill tok/s, batches of 64 ({} tokens) | {batch_tps:.2} | {batch_w_tps:.2} |\n\
             | Logits bit-identical | | {} |\n\n\
             VmRSS barely moves here: the allocator keeps the memory these matrices used. The peak RSS \
             of a process that never loads them (`load_streaming`) is measured in its own process below.\n",
            mib(w_before),
            mib(m.resident_bytes()),
            mib(freed_w),
            mib(largest),
            kmib(rss_before),
            kmib(rss_w),
            long_ids.len(),
            hash_res == hash_w,
        );
        println!("{weights_section}");
        let report = format!(
            "{report}{mixed}{ab}{prefill}{embd_section}{prefix_section}{kv16_section}{weights_section}{diagnostics}"
        );
        std::fs::write(root.join("tensor_benchmark_report.md"), &report).unwrap();
        println!("{report}");
        assert!(
            first.contains("Paris"),
            "reference continuation of the first prompt: {first:?}"
        );
        assert!(pct >= 90.0, "parity {pct:.2}%");
    }

    /// Compares both paths with llama.cpp on the same token sequences. Needs `qwen2_steps.tsv`
    /// (from `real_qwen2_greedy_parity_report`) and `llama_ref.tsv` (from `tools/llama_ref`) in
    /// the workspace root; appends a section to `tensor_benchmark_report.md`.
    #[test]
    #[ignore = "needs qwen2_steps.tsv and llama_ref.tsv"]
    fn llama_cpp_comparison_report() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (Ok(ours), Ok(theirs)) = (
            std::fs::read_to_string(root.join("qwen2_steps.tsv")),
            std::fs::read_to_string(root.join("llama_ref.tsv")),
        ) else {
            println!("comparison inputs not found; skipping");
            return;
        };
        let mut llama: HashMap<(usize, usize), (usize, f64)> = HashMap::new();
        let (mut tok_same, mut tok_total) = (0usize, 0usize);
        for line in theirs.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f.first() {
                Some(&"tok") if f.len() >= 3 => {
                    tok_total += 1;
                    tok_same += usize::from(f[2] == "1");
                }
                Some(&"pos") if f.len() == 5 => {
                    llama.insert(
                        (f[1].parse().unwrap(), f[2].parse().unwrap()),
                        (f[3].parse().unwrap(), f[4].parse().unwrap()),
                    );
                }
                _ => {}
            }
        }
        let (mut n, mut ref_hit, mut opt_hit) = (0usize, 0usize, 0usize);
        let (mut nll_r, mut nll_o, mut nll_l) = (0f64, 0f64, 0f64);
        for line in ours.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 6, "bad qwen2_steps.tsv line");
            let key = (f[0].parse().unwrap(), f[1].parse().unwrap());
            let (l_arg, l_nll) = *llama.get(&key).expect("llama.cpp is missing a position");
            let (r_arg, o_arg): (usize, usize) = (f[2].parse().unwrap(), f[3].parse().unwrap());
            n += 1;
            ref_hit += usize::from(r_arg == l_arg);
            opt_hit += usize::from(o_arg == l_arg);
            nll_r += f[4].parse::<f64>().unwrap();
            nll_o += f[5].parse::<f64>().unwrap();
            nll_l += l_nll;
        }
        assert!(
            n > 0 && n == llama.len(),
            "{n} positions here, {} from llama.cpp",
            llama.len()
        );
        let ppl = |s: f64| (s / n as f64).exp();
        let (pr, po, pl) = (ppl(nll_r), ppl(nll_o), ppl(nll_l));
        let pct = |h: usize| 100.0 * h as f64 / n as f64;
        let section = format!(
            "\n## Independent reference: llama.cpp (CPU, same token sequences)\n\n\
             | Metric | Value |\n|---|---|\n\
             | Positions compared | {n} |\n\
             | Tokenizer: prompts with the same ids as llama.cpp | {tok_same}/{tok_total} |\n\
             | Next-token argmax, optimized vs llama.cpp | {opt_hit}/{n} ({:.2}%) |\n\
             | Next-token argmax, f64 reference vs llama.cpp | {ref_hit}/{n} ({:.2}%) |\n\
             | Perplexity: llama.cpp / optimized / f64 reference | {pl:.4} / {po:.4} / {pr:.4} |\n\
             | ppl_delta optimized vs llama.cpp | {:.4} |\n\
             | ppl_delta f64 reference vs llama.cpp | {:.4} |\n",
            pct(opt_hit),
            pct(ref_hit),
            (po - pl).abs(),
            (pr - pl).abs(),
        );
        let mut report =
            std::fs::read_to_string(root.join("tensor_benchmark_report.md")).unwrap_or_default();
        report.push_str(&section);
        std::fs::write(root.join("tensor_benchmark_report.md"), report).unwrap();
        println!("{section}");
    }
}
