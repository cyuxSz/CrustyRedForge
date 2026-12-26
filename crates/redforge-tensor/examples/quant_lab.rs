//! Quantizer laboratory: quantizes the original weights with several recipes, all in ggml's
//! `Q4_0` layout, and scores each one against the original model at full precision.
//!
//! ```text
//! quant_lab --orig model.safetensors --gguf official-q4_0.gguf --calib text --eval name=text \
//!           --recipes ref,ls,imx,cd4 [--seq 512] [--calib-seqs 48] [--eval-seqs 24] \
//!           [--write recipe=out.gguf] [--out table.md]
//! ```
//! The official GGUF supplies the metadata, the tokenizer and the baseline. Weights are read with
//! the size limits of [`redforge_tensor::gguf`] and [`redforge_tensor::safetensors`].

use redforge_tensor::batch::{
    LayerVecs, Packed, SITES, Score, Weight, add, apply, attention, fake_q8, gram, matmul, mirror,
    rmsnorm_rows, run_layer, score, site_shape, swiglu, threads,
};
use redforge_tensor::gguf::{GgmlType, GgufFile, GgufLimits, GgufValue};
use redforge_tensor::quantize::{
    B, Codes, DiagWeight, OutTensor, q4_bytes, q4_ref, q4_rows_diag, q8_rows, solve_rows,
    write_gguf,
};
use redforge_tensor::qwen2::{Path, Qwen2Config, Qwen2Model, Tokenizer, argmax, with_pool};
use redforge_tensor::safetensors::SafeTensors;
use redforge_tensor::{CpuSwarBackend, Q4Block, f16_to_f32};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::sync::Mutex;
use std::time::Instant;

type Res<T> = Result<T, String>;
/// Scored positions of each sequence, as `from..to`.
type Spans = Vec<(usize, usize)>;

/// Marks the rung of the ladder that weighs as much as the official file, for `--write`.
const SAME_SIZE: &str = "same size";
/// Tokens evaluated per batch, in sequences.
const BATCH_SEQS: usize = 4;

#[derive(Clone)]
enum Data {
    F32(Vec<f32>),
    Q4(Vec<Q4Block>),
    Q8(Vec<u8>),
}

impl Data {
    fn dense(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::Q4(b) => {
                let mut out = Vec::with_capacity(b.len() * B);
                for c in b.iter().map(Codes::unpack) {
                    out.extend(c.q.iter().map(|q| f32::from(*q) * c.d));
                }
                out
            }
            Self::Q8(raw) => {
                let mut out = Vec::with_capacity(raw.len() / 34 * B);
                for b in raw.as_chunks::<34>().0 {
                    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    out.extend(b[2..].iter().map(|q| f32::from(*q as i8) * d));
                }
                out
            }
        }
    }

    fn quantized(&self) -> bool {
        !matches!(self, Self::F32(_))
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::Q4(b) => b.len() * 18,
            Self::Q8(b) => b.len(),
        }
    }
}

/// A full set of quantized matrices. `head` is `None` when the embedding doubles as the LM head.
#[derive(Clone)]
struct Cand {
    layers: Vec<Vec<Data>>,
    embd: Data,
    head: Option<Data>,
    /// Norms, biases and final norm when they are not the original model's (the official file was
    /// rescaled before quantizing).
    vecs: Option<(Vec<LayerVecs>, Vec<f32>)>,
}

impl Cand {
    fn bytes(&self) -> usize {
        self.embd.bytes()
            + self.head.as_ref().map_or(0, Data::bytes)
            + self.layers.iter().flatten().map(Data::bytes).sum::<usize>()
    }
}

struct Orig {
    st: SafeTensors,
    file: Mutex<BufReader<File>>,
    cfg: Qwen2Config,
    basis: Option<Basis>,
}

/// An exact change of basis of the original model: which channels share a block, and how large
/// each one is, can be chosen freely as long as writers and readers of a channel agree.
/// Orders map the new index to the old one; gains multiply a reader's columns and divide the
/// writer (a norm weight, `ffn_up`'s rows or `attn_v`'s rows and bias).
struct Basis {
    residual: Vec<usize>,
    layers: Vec<LayerBasis>,
}

#[derive(Default)]
struct LayerBasis {
    att_gain: Vec<f32>,
    ffn_gain: Vec<f32>,
    ffn: (Vec<usize>, Vec<f32>),
    value: (Vec<usize>, Vec<f32>),
}

/// `out[r][c] = w[rows[r]][cols[c]] * gain[c] / div[r]`.
fn remap(
    w: &[f32],
    n_cols: usize,
    rows: Option<&[usize]>,
    div: Option<&[f32]>,
    cols: Option<(&[usize], &[f32])>,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(w.len());
    for r in 0..w.len() / n_cols {
        let src = &w[rows.map_or(r, |p| p[r]) * n_cols..][..n_cols];
        let k = div.map_or(1.0, |d| 1.0 / d[r]);
        match cols {
            Some((p, g)) => out.extend(p.iter().zip(g).map(|(c, g)| src[*c] * g * k)),
            None => out.extend(src.iter().map(|v| v * k)),
        }
    }
    out
}

fn column_rms(w: &[f32], cols: usize) -> Vec<f32> {
    let mut s = vec![0.0f64; cols];
    for row in w.chunks_exact(cols) {
        for (a, v) in s.iter_mut().zip(row) {
            *a += f64::from(*v).powi(2);
        }
    }
    let n = (w.len() / cols) as f64;
    s.iter().map(|v| (v / n).sqrt() as f32).collect()
}

/// Indices sorted by size inside each group of `group` consecutive ones, or left alone.
fn order(size: &[f32], group: usize, sort: bool) -> Vec<usize> {
    let mut p: Vec<usize> = (0..size.len()).collect();
    if sort {
        for g in p.chunks_mut(group) {
            g.sort_by(|a, b| size[*a].total_cmp(&size[*b]));
        }
    }
    p
}

/// Power-of-`-beta` gains that shrink the spread between channels, for channels in order `p`.
fn gains(size: &[f32], p: &[usize], beta: f32) -> Vec<f32> {
    let mean = size.iter().sum::<f32>() / size.len() as f32;
    p.iter()
        .map(|i| (size[*i] / mean).max(1e-3).powf(-beta))
        .collect()
}

const HF_SITES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

impl Orig {
    fn get(&self, name: &str, len: usize) -> Res<Vec<f32>> {
        let t = self
            .st
            .tensor(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if t.elements != len as u64 {
            return Err(format!("{name}: {} elements, expected {len}", t.elements));
        }
        let mut f = self.file.lock().map_err(|_| "poisoned reader")?;
        self.st.read_f32(&mut *f, t)
    }

    fn raw_site(&self, l: usize, s: usize) -> Res<Vec<f32>> {
        let (r, c) = site_shape(&self.cfg, s);
        self.get(&format!("model.layers.{l}.{}.weight", HF_SITES[s]), r * c)
    }

    fn site(&self, l: usize, s: usize) -> Res<Vec<f32>> {
        let w = self.raw_site(l, s)?;
        let Some(b) = &self.basis else { return Ok(w) };
        let (c, lb, res) = (&self.cfg, &b.layers[l], b.residual.as_slice());
        let cols = site_shape(c, s).1;
        let (ffn, value) = (&lb.ffn, &lb.value);
        Ok(match s {
            0 | 1 => remap(&w, cols, None, None, Some((res, &lb.att_gain))),
            2 => remap(
                &w,
                cols,
                Some(&value.0),
                Some(&value.1),
                Some((res, &lb.att_gain)),
            ),
            3 => {
                let (hd, group) = (c.head_dim, c.n_head / c.n_kv_head);
                let kv = |h: usize, i: usize| h / group * hd + i;
                let idx = |f: &dyn Fn(usize, usize) -> usize| -> Vec<usize> {
                    (0..c.n_head)
                        .flat_map(|h| (0..hd).map(move |i| (h, i)))
                        .map(|(h, i)| f(h, i))
                        .collect()
                };
                let p = idx(&|h, i| h * hd + value.0[kv(h, i)] % hd);
                let g: Vec<f32> = idx(&kv).iter().map(|k| value.1[*k]).collect();
                remap(&w, cols, Some(res), None, Some((&p, &g)))
            }
            4 => remap(&w, cols, Some(&ffn.0), None, Some((res, &lb.ffn_gain))),
            5 => remap(
                &w,
                cols,
                Some(&ffn.0),
                Some(&ffn.1),
                Some((res, &lb.ffn_gain)),
            ),
            _ => remap(&w, cols, Some(res), None, Some((&ffn.0, &ffn.1))),
        })
    }

    /// Groups channels of similar weight size into the same blocks (`sort`) and evens them out
    /// (`beta`). Permutations for grouped quantization follow PermuQuant and PQF; moving scale
    /// between a channel's writer and readers follows cross-layer equalization and AWQ.
    fn choose_basis(&self, sort: bool, beta: f32) -> Res<Basis> {
        let c = &self.cfg;
        let mut size = vec![0.0f32; c.dim];
        let mut layers = Vec::new();
        for l in 0..c.n_layer {
            let site = |s: usize| {
                self.raw_site(l, s)
                    .map(|w| column_rms(&w, site_shape(c, s).1))
            };
            let mean = |a: &[Vec<f32>]| -> Vec<f32> {
                (0..a[0].len())
                    .map(|j| (a.iter().map(|v| v[j] * v[j]).sum::<f32>() / a.len() as f32).sqrt())
                    .collect()
            };
            let att = mean(&[site(0)?, site(1)?, site(2)?]);
            let ffn = mean(&[site(4)?, site(5)?]);
            for v in [&att, &ffn] {
                let m = v.iter().sum::<f32>() / c.dim as f32;
                add(&mut size, &v.iter().map(|x| x / m).collect::<Vec<_>>());
            }
            let down = site(6)?;
            // attn_output columns that read the same value channel are chosen together.
            let o = site(3)?;
            let (hd, group) = (c.head_dim, c.n_head / c.n_kv_head);
            let value: Vec<f32> = (0..c.n_kv_head * hd)
                .map(|k| {
                    let s: f32 = (0..group)
                        .map(|g| o[(k / hd * group + g) * hd + k % hd].powi(2))
                        .sum();
                    (s / group as f32).sqrt()
                })
                .collect();
            let (pf, pv) = (order(&down, c.ffn_dim, sort), order(&value, hd, sort));
            let (gf, gv) = (gains(&down, &pf, beta), gains(&value, &pv, beta));
            layers.push(LayerBasis {
                att_gain: att,
                ffn_gain: ffn,
                ffn: (pf, gf),
                value: (pv, gv),
            });
        }
        let residual = order(&size, c.dim, sort);
        for l in &mut layers {
            l.att_gain = gains(&l.att_gain, &residual, beta);
            l.ffn_gain = gains(&l.ffn_gain, &residual, beta);
        }
        Ok(Basis { residual, layers })
    }

    fn vecs(&self, l: usize) -> Res<LayerVecs> {
        let c = &self.cfg;
        let kv = c.n_kv_head * c.head_dim;
        let p = format!("model.layers.{l}");
        let mut v = LayerVecs {
            attn_norm: self.get(&format!("{p}.input_layernorm.weight"), c.dim)?,
            ffn_norm: self.get(&format!("{p}.post_attention_layernorm.weight"), c.dim)?,
            bias: [
                self.get(&format!("{p}.self_attn.q_proj.bias"), c.dim)?,
                self.get(&format!("{p}.self_attn.k_proj.bias"), kv)?,
                self.get(&format!("{p}.self_attn.v_proj.bias"), kv)?,
            ],
        };
        if let Some(b) = &self.basis {
            let lb = &b.layers[l];
            let go = |x: &[f32], p: &[usize], d: &[f32]| -> Vec<f32> {
                p.iter().zip(d).map(|(i, d)| x[*i] / d).collect()
            };
            v.attn_norm = go(&v.attn_norm, &b.residual, &lb.att_gain);
            v.ffn_norm = go(&v.ffn_norm, &b.residual, &lb.ffn_gain);
            v.bias[2] = go(&v.bias[2], &lb.value.0, &lb.value.1);
        }
        Ok(v)
    }

    fn residual_order(&self, w: Vec<f32>) -> Vec<f32> {
        match &self.basis {
            Some(b) => remap(
                &w,
                self.cfg.dim,
                None,
                None,
                Some((&b.residual, &vec![1.0; self.cfg.dim])),
            ),
            None => w,
        }
    }

    fn embd(&self) -> Res<Vec<f32>> {
        self.get("model.embed_tokens.weight", self.cfg.vocab * self.cfg.dim)
            .map(|w| self.residual_order(w))
    }

    fn out_norm(&self) -> Res<Vec<f32>> {
        self.get("model.norm.weight", self.cfg.dim)
            .map(|w| self.residual_order(w))
    }
}

fn config(g: &GgufFile) -> Res<Qwen2Config> {
    let u = |k: &str| {
        g.metadata(k)
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| format!("missing {k}"))
    };
    let f = |k: &str| match g.metadata(k) {
        Some(GgufValue::F32(v)) => Ok(*v),
        _ => Err(format!("missing {k}")),
    };
    let (dim, n_head) = (
        u("qwen2.embedding_length")?,
        u("qwen2.attention.head_count")?,
    );
    let vocab = g
        .tensor("token_embd.weight")
        .and_then(|t| t.dims.get(1))
        .ok_or("no token_embd")?;
    let cfg = Qwen2Config {
        n_layer: u("qwen2.block_count")?,
        dim,
        ffn_dim: u("qwen2.feed_forward_length")?,
        n_head,
        n_kv_head: u("qwen2.attention.head_count_kv")?,
        head_dim: dim.checked_div(n_head).unwrap_or(0),
        vocab: *vocab as usize,
        rope_base: f("qwen2.rope.freq_base")?,
        rms_eps: f("qwen2.attention.layer_norm_rms_epsilon")?,
    };
    if cfg.head_dim == 0
        || cfg.dim != cfg.head_dim * cfg.n_head
        || cfg.n_kv_head == 0
        || !cfg.n_head.is_multiple_of(cfg.n_kv_head)
        || !cfg.dim.is_multiple_of(B)
        || !cfg.ffn_dim.is_multiple_of(B)
        || cfg.n_layer > 1024
    {
        return Err("inconsistent sizes in the GGUF metadata".into());
    }
    Ok(cfg)
}

/// `n` sequences of `seq` tokens from evenly spaced places of `text`.
fn sample(tok: &Tokenizer, text: &str, n: usize, seq: usize) -> Res<Vec<Vec<usize>>> {
    let window = seq * 12;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut at = (text.len().saturating_sub(window)) / n.max(1) * i;
        while !text.is_char_boundary(at) {
            at += 1;
        }
        // Start at a line break so no word is cut.
        at += text[at..].find('\n').map_or(0, |k| k + 1);
        let mut end = (at + window).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let mut ids = tok.encode(&text[at..end])?;
        if ids.len() < seq {
            return Err(format!("window {i} has only {} tokens", ids.len()));
        }
        ids.truncate(seq);
        out.push(ids);
    }
    Ok(out)
}

fn embed(embd: &[f32], dim: usize, seqs: &[Vec<usize>]) -> Vec<f32> {
    let mut x = Vec::with_capacity(seqs.iter().map(Vec::len).sum::<usize>() * dim);
    for t in seqs.iter().flatten() {
        x.extend_from_slice(&embd[t * dim..(t + 1) * dim]);
    }
    x
}

/// Second-moment statistics of one site's input. `h` is of the input the quantized layer will
/// see; `cross[j][k]` pairs it with the original model's input when the two differ.
struct Gram {
    cols: usize,
    h: Vec<f32>,
    cross: Option<Vec<f32>>,
    /// `residual error ᵀ · input` (`dim × cols`), for sites that write to the residual stream.
    drift: Option<Vec<f32>>,
}

impl Gram {
    fn new(cols: usize, cross: bool) -> Self {
        Self {
            cols,
            h: vec![0.0; cols * cols],
            cross: cross.then(|| vec![0.0; cols * cols]),
            drift: None,
        }
    }

    /// Lets this site also cancel the residual stream's error so far: `fp - own` per token.
    fn add_drift(&mut self, seen: &[f32], fp: &[f32], own: &[f32], dim: usize, share: f32) {
        let d = self.drift.get_or_insert_with(|| vec![0.0; dim * self.cols]);
        const T: usize = 1024;
        for ((s, f), o) in seen
            .chunks(T * self.cols)
            .zip(fp.chunks(T * dim))
            .zip(own.chunks(T * dim))
        {
            let n = s.len() / self.cols;
            let mut e = vec![0.0f32; f.len()];
            let mut st = vec![0.0f32; s.len()];
            for t in 0..n {
                for r in 0..dim {
                    e[r * n + t] = share * (f[t * dim + r] - o[t * dim + r]);
                }
                for j in 0..self.cols {
                    st[j * n + t] = s[t * self.cols + j];
                }
            }
            let mut out = vec![0.0f32; dim * self.cols];
            matmul(&e, &Packed::new(&st, self.cols, n), &mut out);
            add(d, &out);
        }
    }

    /// `seen` is what the quantized layer gets, `fp` what the original layer gets.
    fn add(&mut self, seen: &[f32], fp: &[f32]) {
        for (s, f) in seen
            .chunks(1024 * self.cols)
            .zip(fp.chunks(1024 * self.cols))
        {
            gram(s, s, self.cols, &mut self.h, true);
            if let Some(g) = &mut self.cross {
                gram(s, f, self.cols, g, false);
            }
        }
    }

    fn finish(mut self) -> Self {
        mirror(&mut self.h, self.cols);
        self
    }

    fn diag(&self) -> Vec<f32> {
        (0..self.cols).map(|j| self.h[j * self.cols + j]).collect()
    }
}

/// Coordinate descent from the diagonal optimum. `damp` is relative to the mean diagonal.
fn solve(w: &[f32], g: &Gram, sweeps: usize, damp: f32) -> Vec<Q4Block> {
    let cols = g.cols;
    let rows = w.len() / cols;
    let diag = g.diag();
    let mut h = g.h.clone();
    let lam = damp * diag.iter().sum::<f32>() / cols as f32;
    for j in 0..cols {
        h[j * cols + j] += lam;
    }
    let init = par_blocks(w, cols, |x| {
        q4_rows_diag(x, cols, &diag, DiagWeight::Activation)
    });
    let dense = codes_dense(&init);
    let ph = Packed::new(&h, cols, cols);
    let mut grad = vec![0.0f32; w.len()];
    match &g.cross {
        None => {
            let e: Vec<f32> = w.iter().zip(&dense).map(|(a, b)| a - b).collect();
            matmul(&e, &ph, &mut grad);
        }
        Some(c) => {
            let mut b = vec![0.0f32; w.len()];
            matmul(w, &Packed::new(c, cols, cols), &mut b);
            if let Some(d) = &g.drift {
                add(&mut b, d);
            }
            matmul(&dense, &ph, &mut grad);
            for ((g, b), w) in grad.iter_mut().zip(&b).zip(w) {
                *g = b + lam * w - *g;
            }
        }
    }
    let mut codes = init;
    let per = rows.div_ceil(threads() * 8).max(1);
    let jobs: Vec<_> = codes
        .chunks_mut(per * cols / B)
        .zip(grad.chunks_mut(per * cols))
        .collect();
    let jobs = Mutex::new(jobs);
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| {
                loop {
                    let job = jobs.lock().ok().and_then(|mut j| j.pop());
                    let Some((c, g)) = job else { break };
                    solve_rows(&h, cols, c, g, sweeps);
                }
            });
        }
    });
    codes.iter().map(Codes::pack).collect()
}

fn codes_dense(c: &[Codes]) -> Vec<f32> {
    c.iter()
        .flat_map(|c| c.q.iter().map(|q| f32::from(*q) * c.d))
        .collect()
}

fn par_blocks<T: Send>(w: &[f32], cols: usize, f: impl Fn(&[f32]) -> Vec<T> + Sync) -> Vec<T> {
    let per = (w.len() / cols).div_ceil(threads()).max(1) * cols;
    std::thread::scope(|s| {
        let hs: Vec<_> = w.chunks(per).map(|x| s.spawn(|| f(x))).collect();
        hs.into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

fn q4_diag(w: &[f32], cols: usize, act2: &[f32], mode: DiagWeight) -> Data {
    Data::Q4(par_blocks(w, cols, |x| {
        q4_rows_diag(x, cols, act2, mode)
            .iter()
            .map(Codes::pack)
            .collect()
    }))
}

fn q4_plain(w: &[f32], cols: usize) -> Data {
    Data::Q4(par_blocks(w, cols, |x| {
        x.as_chunks::<B>().0.iter().map(q4_ref).collect()
    }))
}

/// A named way of quantizing every matrix.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Recipe {
    base: Base,
    /// Calibrate on the partly quantized model's own (rounded) inputs, layer after layer.
    sequential: bool,
    /// Share of the residual stream's accumulated error to cancel in `attn_output` and
    /// `ffn_down` (sequential only), as LoaQ does with a tuned strength.
    drift: f32,
    /// In those two sites, weigh each token by the norm that follows, so the few tokens with
    /// huge activations do not decide the fit (LoaQ's normalized target).
    even: bool,
    /// Account for the `Q8_0` rounding of the inputs.
    q8_aware: bool,
    /// Sites that get the recipe's method; the others get `Diag(Activation)`.
    mask: u8,
    damp: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Base {
    Ref,
    Diag(DiagWeight),
    Descent(usize),
}

/// `ref | ls | imx | imxll | cdN | q8cdN | seqN | resN | resN*strength`, `n` in front for
/// the normalized target, plus `@o`, `@v`, `@ov` (only those sites) and
/// `/damp`.
fn recipe(name: &str) -> Res<Recipe> {
    let (name, damp) = match name.split_once('/') {
        Some((n, d)) => (n, d.parse::<f32>().map_err(|e| e.to_string())?),
        None => (name, 0.01),
    };
    let (name, mask) = match name.split_once('@') {
        Some((n, "o")) => (n, 1 << 3),
        Some((n, "v")) => (n, 1 << 2),
        Some((n, "ov")) => (n, 1 << 3 | 1 << 2),
        Some((_, m)) => return Err(format!("unknown sites `{m}`")),
        None => (name, 0x7F),
    };
    let sweeps = |s: &str| s.parse::<usize>().map_err(|e| format!("{name}: {e}"));
    let (name, even) = match name.strip_prefix('n') {
        Some(n) => (n, true),
        None => (name, false),
    };
    let (name, drift) = match (name.starts_with("res"), name.split_once('*')) {
        (true, Some((n, d))) => (n, d.parse::<f32>().map_err(|e| e.to_string())?),
        (true, None) => (name, 1.0),
        (false, _) => (name, 0.0),
    };
    let (base, sequential, q8_aware) = match name {
        "ref" => (Base::Ref, false, false),
        "ls" => (Base::Diag(DiagWeight::None), false, false),
        "imx" => (Base::Diag(DiagWeight::Activation), false, false),
        "imxll" => (Base::Diag(DiagWeight::LlamaImatrix), false, false),
        n if n.starts_with("q8cd") => (Base::Descent(sweeps(&n[4..])?), false, true),
        n if n.starts_with("cd") => (Base::Descent(sweeps(&n[2..])?), false, false),
        n if n.starts_with("seq") || drift > 0.0 => (Base::Descent(sweeps(&n[3..])?), true, true),
        other => return Err(format!("unknown recipe `{other}`")),
    };
    Ok(Recipe {
        base,
        sequential,
        drift,
        even,
        q8_aware,
        mask,
        damp,
    })
}

/// Multiplies row `t` of `x` by `s[t]`.
fn scale_rows(x: &[f32], s: &[f32]) -> Vec<f32> {
    let cols = x.len() / s.len();
    x.chunks(cols)
        .zip(s)
        .flat_map(|(r, k)| r.iter().map(move |v| v * k))
        .collect()
}

impl Recipe {
    /// Adds the statistics of a site that writes to the residual stream. `stream` is the stream
    /// before the site in the original model, the same in this recipe's model, and the original
    /// one after the site.
    fn target(
        &self,
        g: &mut Gram,
        seen: &[f32],
        fp: &[f32],
        stream: (&[f32], &[f32], &[f32]),
        dim: usize,
    ) {
        let (before, own, after) = stream;
        if !self.even {
            g.add(seen, fp);
            if self.drift > 0.0 {
                g.add_drift(seen, before, own, dim, self.drift);
            }
            return;
        }
        let s: Vec<f32> = after
            .chunks(dim)
            .map(|r| 1.0 / (r.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6).sqrt())
            .collect();
        let seen = scale_rows(seen, &s);
        g.add(&seen, &scale_rows(fp, &s));
        if self.drift > 0.0 {
            let (b, o) = (scale_rows(before, &s), scale_rows(own, &s));
            g.add_drift(&seen, &b, &o, dim, self.drift);
        }
    }

    fn run(&self, w: &[f32], cols: usize, site: usize, plain: &Gram, own: Option<&Gram>) -> Data {
        let base = if self.mask >> site & 1 == 1 {
            self.base
        } else {
            Base::Diag(DiagWeight::Activation)
        };
        match base {
            Base::Ref => q4_plain(w, cols),
            Base::Diag(m) => q4_diag(w, cols, &plain.diag(), m),
            Base::Descent(n) => Data::Q4(solve(w, own.unwrap_or(plain), n, self.damp)),
        }
    }
}

struct Ctx {
    orig: Orig,
    seq: usize,
}

impl Ctx {
    fn batch(&self) -> usize {
        BATCH_SEQS * self.seq
    }

    fn dense_weight(&self, d: &[f32], site: usize, q8: bool) -> Weight {
        let (r, c) = site_shape(&self.orig.cfg, site);
        Weight {
            w: Packed::new(d, r, c),
            q8,
        }
    }

    fn weight(&self, d: &Data, site: usize) -> Weight {
        self.dense_weight(&d.dense(), site, d.quantized())
    }

    /// Quantizes the whole model with every recipe from one walk over the calibration text.
    fn calibrate(&self, seqs: &[Vec<usize>], recipes: &[Recipe]) -> Res<Vec<Cand>> {
        let c = self.orig.cfg;
        let (dim, seq, batch) = (c.dim, self.seq, self.batch());
        let table = self.orig.embd()?;
        let head = Data::Q8(q8_rows(&table));
        let embds: Vec<Data> = recipes
            .iter()
            .map(|r| match r.base {
                Base::Ref => q4_plain(&table, dim),
                _ => q4_diag(&table, dim, &[], DiagWeight::None),
            })
            .collect();
        let mut x = embed(&table, dim, seqs);
        // Residual stream of each sequential recipe.
        let mut xs: Vec<Option<Vec<f32>>> = recipes
            .iter()
            .zip(&embds)
            .map(|(r, e)| r.sequential.then(|| embed(&e.dense(), dim, seqs)))
            .collect();
        let mut out: Vec<Vec<Vec<Data>>> = vec![Vec::new(); recipes.len()];
        let fixed_q8 = recipes.iter().any(|r| r.q8_aware && !r.sequential);
        for l in 0..c.n_layer {
            let t0 = Instant::now();
            let lv = self.orig.vecs(l)?;
            let w: Vec<Vec<f32>> = (0..7).map(|s| self.orig.site(l, s)).collect::<Res<_>>()?;
            let ow: Vec<Weight> = (0..7).map(|s| self.dense_weight(&w[s], s, false)).collect();
            let mut done: Vec<Vec<Data>> = vec![Vec::new(); recipes.len()];

            // Runs the recipes for `sites`, which share one input: `fp` in the original model and
            // `own[i]` (already rounded) in sequential recipe `i`.
            let stage = |sites: &[usize],
                         plain: &Gram,
                         q8: Option<&Gram>,
                         own: &[Option<Gram>],
                         done: &mut Vec<Vec<Data>>| {
                for (i, r) in recipes.iter().enumerate() {
                    let g = own[i].as_ref().or(if r.q8_aware { q8 } else { None });
                    for &s in sites {
                        done[i].push(r.run(&w[s], site_shape(&c, s).1, s, plain, g));
                    }
                }
            };
            let grams = |fp: &[f32], own: &[Option<Vec<f32>>], cols: usize| {
                let mut plain = Gram::new(cols, false);
                plain.add(fp, fp);
                let q8 = fixed_q8.then(|| {
                    let mut g = Gram::new(cols, true);
                    g.add(&fake_q8(fp, cols), fp);
                    g.finish()
                });
                let own: Vec<Option<Gram>> = own
                    .iter()
                    .map(|o| {
                        o.as_ref().map(|o| {
                            let mut g = Gram::new(cols, true);
                            g.add(o, fp);
                            g.finish()
                        })
                    })
                    .collect();
                (plain.finish(), q8, own)
            };
            // Attention inputs.
            let h = rmsnorm_rows(&x, &lv.attn_norm, c.rms_eps);
            let hs: Vec<Option<Vec<f32>>> = xs
                .iter()
                .map(|x| {
                    x.as_ref()
                        .map(|x| fake_q8(&rmsnorm_rows(x, &lv.attn_norm, c.rms_eps), dim))
                })
                .collect();
            let (p, q8, own) = grams(&h, &hs, dim);
            stage(&[0, 1, 2], &p, q8.as_ref(), &own, &mut done);
            let att = |h: &[f32], w: [&Weight; 3]| {
                let mut a = Vec::with_capacity(h.len());
                for h in h.chunks(batch * dim) {
                    let [mut q, mut k, mut v] = w.map(|w| apply(w, h, h));
                    a.extend(attention(&c, &lv, &mut q, &mut k, &mut v, seq));
                }
                a
            };
            // attn_output input.
            let a = att(&h, [&ow[0], &ow[1], &ow[2]]);
            let mut a_s: Vec<Option<Vec<f32>>> = Vec::new();
            for (i, h) in hs.iter().enumerate() {
                a_s.push(h.as_ref().map(|h| {
                    let q: Vec<Weight> = (0..3).map(|s| self.weight(&done[i][s], s)).collect();
                    fake_q8(&att(h, [&q[0], &q[1], &q[2]]), dim)
                }));
            }
            drop((h, hs));
            let (p, q8, _) = grams(&a, &[], dim);
            let own_gram = |r: &Recipe, cols: usize| {
                (r.sequential || r.even).then(|| Gram::new(cols, r.sequential))
            };
            let mut own: Vec<Option<Gram>> = recipes.iter().map(|r| own_gram(r, dim)).collect();
            let mut after = x.clone();
            add(&mut after, &apply(&ow[3], &a, &a));
            for (i, r) in recipes.iter().enumerate() {
                if let Some(g) = &mut own[i] {
                    let (a8, xq) = (a_s[i].as_ref().unwrap_or(&a), xs[i].as_ref().unwrap_or(&x));
                    r.target(g, a8, &a, (&x, xq, &after), dim);
                    mirror(&mut g.h, dim);
                }
            }
            stage(&[3], &p, q8.as_ref(), &own, &mut done);
            x = after;
            for (i, a) in a_s.iter().enumerate() {
                if let (Some(a), Some(x)) = (a, &mut xs[i]) {
                    add(x, &apply(&self.weight(&done[i][3], 3), a, a));
                }
            }
            drop((a, a_s));
            // FFN inputs.
            let h = rmsnorm_rows(&x, &lv.ffn_norm, c.rms_eps);
            let hs: Vec<Option<Vec<f32>>> = xs
                .iter()
                .map(|x| {
                    x.as_ref()
                        .map(|x| fake_q8(&rmsnorm_rows(x, &lv.ffn_norm, c.rms_eps), dim))
                })
                .collect();
            let (p, q8, own) = grams(&h, &hs, dim);
            stage(&[4, 5], &p, q8.as_ref(), &own, &mut done);
            drop((p, q8, own));
            // ffn_down input: formed batch by batch, since it is `ffn_dim` wide.
            let glu = |g: &Weight, u: &Weight, h: &[f32]| {
                let mut o = apply(g, h, h);
                swiglu(&mut o, &apply(u, h, h));
                o
            };
            let qw: Vec<Option<[Weight; 2]>> = recipes
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    r.sequential
                        .then(|| [self.weight(&done[i][4], 4), self.weight(&done[i][5], 5)])
                })
                .collect();
            let mut plain = Gram::new(c.ffn_dim, false);
            let mut q8 = fixed_q8.then(|| Gram::new(c.ffn_dim, true));
            let mut own: Vec<Option<Gram>> =
                recipes.iter().map(|r| own_gram(r, c.ffn_dim)).collect();
            for (bi, hb) in h.chunks(batch * dim).enumerate() {
                let g = glu(&ow[4], &ow[5], hb);
                let at = bi * batch * dim;
                let to = at + hb.len();
                let mut after = x[at..to].to_vec();
                add(&mut after, &apply(&ow[6], &g, &g));
                plain.add(&g, &g);
                if let Some(q) = &mut q8 {
                    q.add(&fake_q8(&g, c.ffn_dim), &g);
                }
                for i in 0..recipes.len() {
                    let stream = (&x[at..to], &after);
                    match (&mut own[i], &hs[i], &qw[i], &xs[i]) {
                        (Some(o), Some(h), Some([wg, wu]), Some(xq)) => {
                            let seen = fake_q8(&glu(wg, wu, &h[at..to]), c.ffn_dim);
                            recipes[i].target(o, &seen, &g, (stream.0, &xq[at..to], stream.1), dim);
                        }
                        (Some(o), ..) => {
                            recipes[i].target(o, &g, &g, (stream.0, stream.0, stream.1), dim);
                        }
                        _ => {}
                    }
                }
                x[at..to].copy_from_slice(&after);
            }
            let plain = plain.finish();
            let q8 = q8.map(Gram::finish);
            let own: Vec<Option<Gram>> = own.into_iter().map(|g| g.map(Gram::finish)).collect();
            stage(&[6], &plain, q8.as_ref(), &own, &mut done);
            for i in 0..recipes.len() {
                if let (Some(x), Some(h), Some([wg, wu])) = (&mut xs[i], &hs[i], &qw[i]) {
                    let down = self.weight(&done[i][6], 6);
                    for (xb, hb) in x.chunks_mut(batch * dim).zip(h.chunks(batch * dim)) {
                        let g = fake_q8(&glu(wg, wu, hb), c.ffn_dim);
                        add(xb, &apply(&down, &g, &g));
                    }
                }
            }
            for (o, d) in out.iter_mut().zip(done) {
                o.push(d);
            }
            eprintln!("layer {l}: {:.1} s", t0.elapsed().as_secs_f64());
        }
        Ok(out
            .into_iter()
            .zip(embds)
            .map(|(layers, embd)| Cand {
                layers,
                embd,
                head: Some(head.clone()),
                vecs: None,
            })
            .collect())
    }

    /// Final normalized hidden states. `pick(layer, site)` returns `None` for the original weight.
    fn hidden<'a>(
        &self,
        seqs: &[Vec<usize>],
        embd: &[f32],
        vecs: Option<&(Vec<LayerVecs>, Vec<f32>)>,
        pick: impl Fn(usize, usize) -> Option<&'a Data>,
    ) -> Res<Vec<f32>> {
        let c = self.orig.cfg;
        let mut x = embed(embd, c.dim, seqs);
        for l in 0..c.n_layer {
            let lv = match vecs {
                Some(v) => v.0[l].clone(),
                None => self.orig.vecs(l)?,
            };
            let w: Vec<Weight> = (0..7)
                .map(|s| {
                    Ok(match pick(l, s) {
                        Some(d) => self.weight(d, s),
                        None => self.dense_weight(&self.orig.site(l, s)?, s, false),
                    })
                })
                .collect::<Res<_>>()?;
            let w: [Weight; 7] = w.try_into().map_err(|_| "seven sites")?;
            let seq = seqs[0].len();
            run_layer(&c, &lv, &w, &mut x, seq, (2048 / seq).max(1) * seq);
        }
        let norm = match vecs {
            Some(v) => v.1.clone(),
            None => self.orig.out_norm()?,
        };
        Ok(rmsnorm_rows(&x, &norm, c.rms_eps))
    }

    /// Scores positions `spans[i]` of every sequence: position `p` predicts token `p + 1`.
    fn compare(
        &self,
        seqs: &[Vec<usize>],
        reference: &[f32],
        table: &Packed,
        cand: &[f32],
        head: &Weight,
        spans: &[(usize, usize)],
    ) -> Vec<Score> {
        let c = self.orig.cfg;
        seqs.iter()
            .zip(spans)
            .enumerate()
            .map(|(i, (ids, &(from, to)))| {
                let at = i * ids.len();
                let part = |h: &[f32]| h[(at + from) * c.dim..(at + to) * c.dim].to_vec();
                let mut r = vec![0.0f32; (to - from) * c.vocab];
                matmul(&part(reference), table, &mut r);
                let h = part(cand);
                let l = apply(head, &h, &fake_q8(&h, c.dim));
                score(&r, &l, &ids[from + 1..to + 1], c.vocab)
            })
            .collect()
    }

    /// llama.cpp's perplexity convention: the second half of every sequence.
    fn second_half(&self, n: usize) -> Spans {
        vec![(self.seq / 2, self.seq - 1); n]
    }

    /// The original model's greedy continuation of each line of `text`, `n_new` tokens long,
    /// padded to one length, with every position before the padding scored.
    fn continuations(
        &self,
        tok: &Tokenizer,
        text: &str,
        n_new: usize,
        table: &[f32],
        packed: &Packed,
    ) -> Res<(Vec<Vec<usize>>, Spans)> {
        let c = self.orig.cfg;
        let mut seqs: Vec<Vec<usize>> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| tok.encode(l))
            .collect::<Res<_>>()?;
        let lens: Vec<usize> = seqs.iter().map(Vec::len).collect();
        let max = lens.iter().max().ok_or("no prompts")? + n_new;
        for s in &mut seqs {
            s.resize(max, 0);
        }
        for step in 0..n_new {
            let h = self.hidden(&seqs, table, None, |_, _| None)?;
            for (i, s) in seqs.iter_mut().enumerate() {
                let p = lens[i] + step;
                let mut l = vec![0.0f32; c.vocab];
                matmul(&h[(i * max + p - 1) * c.dim..][..c.dim], packed, &mut l);
                s[p] = argmax(&l);
            }
        }
        let spans = lens.iter().map(|n| (0, n + n_new - 1)).collect();
        Ok((seqs, spans))
    }

    fn write(&self, g: &GgufFile, cand: &Cand, path: &str) -> Res<u64> {
        let mut tensors = Vec::new();
        for t in &g.tensors {
            let data: Data = if t.name == "token_embd.weight" {
                cand.embd.clone()
            } else if t.name == "output.weight" {
                match &cand.head {
                    Some(h) => h.clone(),
                    None => continue,
                }
            } else if t.name == "output_norm.weight" {
                Data::F32(self.orig.out_norm()?)
            } else {
                let rest = t.name.strip_prefix("blk.").ok_or("unknown tensor")?;
                let (l, rest) = rest.split_once('.').ok_or("unknown tensor")?;
                let l: usize = l.parse().map_err(|_| "bad layer number")?;
                let site = SITES
                    .iter()
                    .position(|s| rest.strip_suffix(".weight") == Some(s));
                match site {
                    Some(s) => cand.layers.get(l).ok_or("bad layer number")?[s].clone(),
                    None => {
                        let v = self.orig.vecs(l)?;
                        let [q, k, vv] = v.bias;
                        Data::F32(match rest {
                            "attn_norm.weight" => v.attn_norm,
                            "ffn_norm.weight" => v.ffn_norm,
                            "attn_q.bias" => q,
                            "attn_k.bias" => k,
                            "attn_v.bias" => vv,
                            other => return Err(format!("unknown tensor {other}")),
                        })
                    }
                }
            };
            let (ggml_type, bytes) = match data {
                Data::F32(v) => (
                    GgmlType::F32,
                    v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
                Data::Q4(b) => (GgmlType::Q4_0, q4_bytes(&b)),
                Data::Q8(b) => (GgmlType::Q8_0, b),
            };
            tensors.push(OutTensor {
                name: &t.name,
                dims: t.dims.clone(),
                ggml_type,
                data: bytes.into(),
            });
        }
        let f = File::create(path).map_err(|e| format!("{:?}", e.kind()))?;
        write_gguf(&mut BufWriter::new(f), g, &tensors)
    }
}

impl Ctx {
    /// Damage of quantizing each matrix of `cand` alone: mean KL to the original model, measured
    /// on calibration text. Only the layers from the changed one on are recomputed.
    fn sensitivity(&self, cand: &Cand, seqs: &[Vec<usize>], table: &[f32]) -> Res<Vec<[f64; 7]>> {
        let c = self.orig.cfg;
        let mut states = vec![embed(table, c.dim, seqs)];
        let mut layers = Vec::new();
        for l in 0..c.n_layer {
            let w: Vec<Weight> = (0..7)
                .map(|s| Ok(self.dense_weight(&self.orig.site(l, s)?, s, false)))
                .collect::<Res<_>>()?;
            let w: [Weight; 7] = w.try_into().map_err(|_| "seven sites")?;
            let lv = self.orig.vecs(l)?;
            let mut x = states[l].clone();
            run_layer(&c, &lv, &w, &mut x, self.seq, self.batch());
            states.push(x);
            layers.push((lv, w));
        }
        let norm = self.orig.out_norm()?;
        let id = self.head_weight(table, false);
        let reference = rmsnorm_rows(&states[c.n_layer], &norm, c.rms_eps);
        let mut out = vec![[0.0; 7]; c.n_layer];
        for l in 0..c.n_layer {
            for s in 0..7 {
                let mut x = states[l].clone();
                let q = self.weight(&cand.layers[l][s], s);
                let kept = std::mem::replace(&mut layers[l].1[s], q);
                for (lv, w) in &layers[l..] {
                    run_layer(&c, lv, w, &mut x, self.seq, self.batch());
                }
                layers[l].1[s] = kept;
                let h = rmsnorm_rows(&x, &norm, c.rms_eps);
                let r = self.compare(
                    seqs,
                    &reference,
                    &id.w,
                    &h,
                    &id,
                    &self.second_half(seqs.len()),
                );
                out[l][s] = interval(&r, |s| s.kl / s.n).0;
            }
        }
        Ok(out)
    }

    fn head_weight(&self, w: &[f32], q8: bool) -> Weight {
        Weight {
            w: Packed::new(w, self.orig.cfg.vocab, self.orig.cfg.dim),
            q8,
        }
    }

    /// The size/quality ladder: the embedding and the LM head share one matrix, as in the
    /// original model, and the bytes that frees buy `Q8_0` for the matrices where they pay most.
    fn ladder(
        &self,
        name: &str,
        base: &Cand,
        kl: &[[f64; 7]],
        full: usize,
    ) -> Res<Vec<(String, Cand)>> {
        let table = self.orig.embd()?;
        let mut order: Vec<(f64, usize, usize)> = Vec::new();
        for (l, row) in kl.iter().enumerate() {
            for (s, k) in row.iter().enumerate() {
                let (r, c) = site_shape(&self.orig.cfg, s);
                order.push((k / (r * c) as f64, l, s));
            }
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out = Vec::new();
        let mut c = base.clone();
        c.head = None;
        out.push((format!("{name}, shared Q4_0 table"), c.clone()));
        c.embd = Data::Q8(q8_rows(&table));
        let low = c.bytes();
        out.push((format!("{name}, shared Q8_0 table"), c.clone()));
        let steps = [0.1, 0.25, 0.5, 0.75, 1.0];
        let mut next = 0;
        for (upgraded, &(_, l, s)) in order.iter().enumerate() {
            let w = self.orig.site(l, s)?;
            let new = Data::Q8(q8_rows(&w));
            let after = c.bytes() + new.bytes() - c.layers[l][s].bytes();
            while next < steps.len()
                && after as f64 > low as f64 + steps[next] * (full - low) as f64
            {
                let last = if next + 1 == steps.len() {
                    format!(", {SAME_SIZE}")
                } else {
                    String::new()
                };
                out.push((
                    format!("{name}, shared Q8_0 table + {upgraded} matrices in Q8_0{last}"),
                    c.clone(),
                ));
                next += 1;
            }
            c.layers[l][s] = new;
        }
        out.push(("everything in Q8_0, shared table".into(), c));
        Ok(out)
    }
}

/// Scores the file at `path` through the integer kernels, one token at a time, exactly as
/// [`Ctx::compare`] scores a candidate through the batched evaluator.
fn score_kernels(
    ctx: &Ctx,
    path: &str,
    seqs: &[Vec<usize>],
    reference: &[f32],
    table: &Packed,
    spans: &[(usize, usize)],
) -> Res<Vec<Score>> {
    let lim = GgufLimits::default();
    let mut r = BufReader::new(File::open(path).map_err(|e| format!("{:?}", e.kind()))?);
    let g = GgufFile::read_header(&mut r, &lim).map_err(|e| e.to_string())?;
    let m = Qwen2Model::load(&g, &mut r, &lim)?;
    let c = ctx.orig.cfg;
    with_pool(0, |pool| {
        seqs.iter()
            .zip(spans)
            .enumerate()
            .map(|(i, (ids, &(from, to)))| {
                let mut cache = m.new_cache(to);
                let mut l = Vec::with_capacity((to - from) * c.vocab);
                for (t, id) in ids[..to].iter().enumerate() {
                    let k =
                        m.forward_pooled(*id, &mut cache, Path::Optimized(&CpuSwarBackend), pool)?;
                    if t >= from {
                        l.extend(k);
                    }
                }
                let at = i * ids.len();
                let mut r = vec![0.0f32; (to - from) * c.vocab];
                matmul(
                    &reference[(at + from) * c.dim..(at + to) * c.dim],
                    table,
                    &mut r,
                );
                Ok(score(&r, &l, &ids[from + 1..to + 1], c.vocab))
            })
            .collect()
    })
}

/// Loads the matrices of the official GGUF.
fn official(g: &GgufFile, r: &mut BufReader<File>, cfg: &Qwen2Config) -> Res<Cand> {
    let lim = GgufLimits::default();
    let mut load = |name: &str, rows: usize, cols: usize| -> Res<Data> {
        let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        if t.dims != [cols as u64, rows as u64] {
            return Err(format!("{name}: unexpected shape"));
        }
        let e = |e: redforge_tensor::gguf::GgufError| e.to_string();
        Ok(match t.ggml_type {
            GgmlType::Q4_0 => Data::Q4(g.read_q4_0_blocks(r, t, &lim).map_err(e)?),
            GgmlType::Q8_0 => Data::Q8(g.read_tensor_bytes(r, t, &lim).map_err(e)?),
            _ => return Err(format!("{name}: unexpected type")),
        })
    };
    let layers = (0..cfg.n_layer)
        .map(|l| {
            (0..7)
                .map(|s| {
                    let (rows, cols) = site_shape(cfg, s);
                    load(&format!("blk.{l}.{}.weight", SITES[s]), rows, cols)
                })
                .collect()
        })
        .collect::<Res<_>>()?;
    let (embd, head) = (
        load("token_embd.weight", cfg.vocab, cfg.dim)?,
        load("output.weight", cfg.vocab, cfg.dim)?,
    );
    let mut vec = |name: &str, len: usize| -> Res<Vec<f32>> {
        let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        let v = g.read_f32(r, t, &lim).map_err(|e| e.to_string())?;
        if v.len() == len {
            Ok(v)
        } else {
            Err(format!("{name}: unexpected length"))
        }
    };
    let kv = cfg.n_kv_head * cfg.head_dim;
    let vecs = (0..cfg.n_layer)
        .map(|l| {
            Ok(LayerVecs {
                attn_norm: vec(&format!("blk.{l}.attn_norm.weight"), cfg.dim)?,
                ffn_norm: vec(&format!("blk.{l}.ffn_norm.weight"), cfg.dim)?,
                bias: [
                    vec(&format!("blk.{l}.attn_q.bias"), cfg.dim)?,
                    vec(&format!("blk.{l}.attn_k.bias"), kv)?,
                    vec(&format!("blk.{l}.attn_v.bias"), kv)?,
                ],
            })
        })
        .collect::<Res<Vec<_>>>()?;
    let out_norm = vec("output_norm.weight", cfg.dim)?;
    Ok(Cand {
        embd,
        head: Some(head),
        layers,
        vecs: Some((vecs, out_norm)),
    })
}

/// Mean and paired bootstrap 95% interval over sequences of `f(sums)`.
fn interval(s: &[Score], f: impl Fn(&Score) -> f64) -> (f64, f64, f64) {
    let sum = |it: &mut dyn Iterator<Item = &Score>| {
        it.fold(Score::default(), |a, b| Score {
            nll_ref: a.nll_ref + b.nll_ref,
            nll: a.nll + b.nll,
            kl: a.kl + b.kl,
            same_top1: a.same_top1 + b.same_top1,
            n: a.n + b.n,
        })
    };
    let mean = f(&sum(&mut s.iter()));
    let mut z = 0x1234_5678_9ABC_DEF1u64;
    let mut v: Vec<f64> = (0..2000)
        .map(|_| {
            f(&sum(&mut (0..s.len()).map(|_| {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                &s[(z >> 33) as usize % s.len()]
            })))
        })
        .collect();
    v.sort_by(f64::total_cmp);
    (mean, v[50], v[1949])
}

fn table_row(name: &str, bytes: usize, s: &[Score]) -> String {
    let kl = interval(s, |s| s.kl / s.n);
    let top = interval(s, |s| s.same_top1 / s.n * 100.0);
    let ppl = interval(s, |s| (s.nll / s.n).exp());
    let dl = interval(s, |s| (s.nll - s.nll_ref) / s.n);
    format!(
        "| {name} | {:.1} | {:.5} [{:.5}, {:.5}] | {:.2}% [{:.2}, {:.2}] | {:.4} | {:+.5} [{:+.5}, {:+.5}] |",
        bytes as f64 / 1048576.0,
        kl.0,
        kl.1,
        kl.2,
        top.0,
        top.1,
        top.2,
        ppl.0,
        dl.0,
        dl.1,
        dl.2
    )
}

const TABLE_HEAD: &str = "| recipe | matrices MiB | KL to original, nats [95%] | same top-1 [95%] | perplexity | NLL change [95%] |\n|---|---|---|---|---|---|\n";

/// How closely our `ref` recipe reproduces the official file.
fn reproduction(off: &Cand, ours: &Cand, orig: &Orig) -> Res<String> {
    let mut s = String::from(
        "| tensor group | identical blocks | same scale | same codes | SQNR official | SQNR ours |\n|---|---|---|---|---|---|\n",
    );
    let snr = |w: &[f32], d: &Data| {
        let q = d.dense();
        let (mut n, mut e) = (0.0f64, 0.0f64);
        for (a, b) in w.iter().zip(&q) {
            n += f64::from(*a).powi(2);
            e += f64::from(a - b).powi(2);
        }
        (n, e)
    };
    let mut groups: BTreeMap<String, [f64; 8]> = BTreeMap::new();
    let mut go = |name: &str, w: &[f32], a: &Data, b: &Data| {
        let g = groups.entry(name.to_owned()).or_default();
        let ((n, ea), (_, eb)) = (snr(w, a), snr(w, b));
        match (a, b) {
            (Data::Q4(a), Data::Q4(b)) => {
                for (x, y) in a.iter().zip(b) {
                    g[0] += 1.0;
                    g[1] += f64::from(u8::from(x == y));
                    g[2] += f64::from(u8::from(x.d_bits == y.d_bits));
                    g[3] += f64::from(u8::from(x.qs == y.qs));
                }
            }
            (Data::Q8(a), Data::Q8(b)) => {
                for (x, y) in a.as_chunks::<34>().0.iter().zip(b.as_chunks::<34>().0) {
                    g[0] += 1.0;
                    g[1] += f64::from(u8::from(x == y));
                    g[2] += f64::from(u8::from(x[..2] == y[..2]));
                    g[3] += f64::from(u8::from(x[2..] == y[2..]));
                }
            }
            _ => {}
        }
        g[4] += n;
        g[5] += ea;
        g[6] += eb;
    };
    let table = orig.embd()?;
    go("token_embd", &table, &off.embd, &ours.embd);
    if let (Some(a), Some(b)) = (&off.head, &ours.head) {
        go("output (Q8_0)", &table, a, b);
    }
    // Column scales the official file moved from the weights into its norms.
    let scales = |ours: &[f32], theirs: &[f32]| -> Vec<f32> {
        ours.iter().zip(theirs).map(|(a, b)| a / b).collect()
    };
    let identity: Vec<usize> = (0..orig.cfg.dim).collect();
    let (mut spread, mut n) = ([f32::INFINITY, 0.0], 0.0);
    let mut moved = 0.0;
    for l in 0..orig.cfg.n_layer {
        let lv = orig.vecs(l)?;
        let theirs = off.vecs.as_ref().map_or(&lv, |v| &v.0[l]);
        let att = scales(&lv.attn_norm, &theirs.attn_norm);
        let ffn = scales(&lv.ffn_norm, &theirs.ffn_norm);
        for k in att.iter().chain(&ffn) {
            spread = [spread[0].min(*k), spread[1].max(*k)];
            moved += f32::from(u8::from((k - 1.0).abs() > 1e-3));
            n += 1.0;
        }
        for (i, name) in SITES.iter().enumerate() {
            let w = orig.site(l, i)?;
            let cols = site_shape(&orig.cfg, i).1;
            let k = match i {
                0..=2 => &att,
                4 | 5 => &ffn,
                _ => {
                    go(name, &w, &off.layers[l][i], &ours.layers[l][i]);
                    continue;
                }
            };
            let w = remap(&w, cols, None, None, Some((&identity, k)));
            go(name, &w, &off.layers[l][i], &q4_plain(&w, cols));
        }
    }
    let _ = writeln!(
        s,
        "| (official norms / original norms) | {:.1}% of the channels were rescaled, by {:.3} to {:.3} | | | | |",
        100.0 * moved / n,
        spread[0],
        spread[1]
    );
    for (k, g) in groups {
        let _ = writeln!(
            s,
            "| {k} | {:.3}% | {:.3}% | {:.3}% | {:.2} dB | {:.2} dB |",
            100.0 * g[1] / g[0],
            100.0 * g[2] / g[0],
            100.0 * g[3] / g[0],
            10.0 * (g[4] / g[5]).log10(),
            10.0 * (g[4] / g[6]).log10()
        );
    }
    Ok(s)
}

fn main() -> Res<()> {
    let mut opt: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        let v = args.next().ok_or_else(|| format!("{k} needs a value"))?;
        opt.entry(k).or_default().push(v);
    }
    let one = |k: &str| {
        opt.get(k)
            .and_then(|v| v.first())
            .cloned()
            .ok_or_else(|| format!("missing {k}"))
    };
    let num =
        |k: &str, d: usize| one(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("bad {k}")));
    let open = |p: &str| {
        File::open(p)
            .map(BufReader::new)
            .map_err(|e| format!("{k}: {:?}", e.kind(), k = p))
    };
    let text = |p: &str| std::fs::read_to_string(p).map_err(|e| format!("{p}: {:?}", e.kind()));

    let mut gr = open(&one("--gguf")?)?;
    let g = GgufFile::read_header(&mut gr, &GgufLimits::default()).map_err(|e| e.to_string())?;
    let cfg = config(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut sr = open(&one("--orig")?)?;
    let st = SafeTensors::read_header(&mut sr)?;
    let mut ctx = Ctx {
        orig: Orig {
            st,
            file: Mutex::new(sr),
            cfg,
            basis: None,
        },
        seq: num("--seq", 512)?,
    };
    // `--basis sort`, `--basis 0.5` or `--basis sort,0.5`.
    if let Ok(v) = one("--basis") {
        let beta = v
            .split(',')
            .find_map(|x| x.parse::<f32>().ok())
            .unwrap_or(0.0);
        let sort = v.split(',').any(|x| x == "sort");
        ctx.orig.basis = Some(ctx.orig.choose_basis(sort, beta)?);
    }
    let ctx = ctx;
    let mut report = String::new();
    let off = official(&g, &mut gr, &cfg)?;
    let names: Vec<String> = one("--recipes")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let recipes: Vec<Recipe> = names.iter().map(|n| recipe(n)).collect::<Res<_>>()?;

    let mut cands: Vec<(String, Cand)> = Vec::new();
    // The official file is in the original basis, so it is only comparable there.
    if ctx.orig.basis.is_none() {
        cands.push(("official Q4_0".into(), off));
    }
    let first = cands.len();
    if !recipes.is_empty() {
        let calib = sample(
            &tok,
            &text(&one("--calib")?)?,
            num("--calib-seqs", 48)?,
            ctx.seq,
        )?;
        let t = Instant::now();
        let made = ctx.calibrate(&calib, &recipes)?;
        eprintln!(
            "calibration and quantization: {:.0} s",
            t.elapsed().as_secs_f64()
        );
        cands.extend(names.iter().cloned().zip(made));
    }
    if let (Some(i), 1) = (names.iter().position(|n| n == "ref"), first) {
        report.push_str("### Reproducing the official file with ggml's reference method\n\n");
        report.push_str(&reproduction(&cands[0].1, &cands[i + 1].1, &ctx.orig)?);
        report.push('\n');
        print!("{report}");
    }
    // `--mix recipe`: size against quality, starting from that recipe.
    if let Ok(name) = one("--mix") {
        let i = cands
            .iter()
            .position(|c| c.0 == name)
            .ok_or_else(|| format!("no recipe {name}"))?;
        let mut seqs = sample(
            &tok,
            &text(&one("--calib")?)?,
            num("--mix-seqs", 4)? + 1,
            ctx.seq,
        )?;
        seqs.remove(0); // shared with the calibration sample
        let t = Instant::now();
        let table = ctx.orig.embd()?;
        let kl = ctx.sensitivity(&cands[i].1, &seqs, &table)?;
        eprintln!("sensitivity: {:.0} s", t.elapsed().as_secs_f64());
        let mut line = format!(
            "### KL ×1e5 to the original when only one matrix is in Q4_0 (`{name}`)\n\n| layer | {} |\n|---|{}\n",
            SITES.join(" | "),
            "---|".repeat(7)
        );
        for (l, row) in kl.iter().enumerate() {
            let cells: Vec<String> = row.iter().map(|k| format!("{:.1}", k * 1e5)).collect();
            let _ = writeln!(line, "| {l} | {} |", cells.join(" | "));
        }
        let mut order: Vec<String> = Vec::new();
        let full = cands[i].1.bytes();
        let more = ctx.ladder(&name, &cands[i].1, &kl, full)?;
        for (n, c) in &more {
            order.push(format!("{n}: {} bytes", c.bytes()));
        }
        let _ = writeln!(line, "\n{}\n", order.join("; "));
        print!("{line}");
        report.push_str(&line);
        cands.extend(more);
    }
    let mut written: Vec<(String, String, usize)> = Vec::new();
    for w in opt.get("--write").into_iter().flatten() {
        let (name, path) = w.split_once('=').ok_or("--write recipe=path")?;
        let c = cands
            .iter()
            .find(|c| c.0 == name || (name == SAME_SIZE && c.0.ends_with(SAME_SIZE)))
            .ok_or_else(|| format!("no recipe {name}"))?;
        let n = ctx.write(&g, &c.1, path)?;
        let line = format!(
            "Wrote `{name}`: {n} bytes (official file: {} bytes)\n\n",
            g.file_len
        );
        print!("{line}");
        report.push_str(&line);
        written.push((name.to_owned(), path.to_owned(), c.1.bytes()));
    }

    let table = ctx.orig.embd()?;
    let ptable = Packed::new(&table, cfg.vocab, cfg.dim);
    let n_eval = num("--eval-seqs", 24)?;
    for e in opt.get("--eval").into_iter().flatten() {
        let (name, path) = e.split_once('=').ok_or("--eval name=path")?;
        let t = Instant::now();
        // `prompts=file`: one prompt per line, continued greedily by the original model.
        let (seqs, spans) = if name == "prompts" {
            ctx.continuations(&tok, &text(path)?, 16, &table, &ptable)?
        } else {
            let s = sample(&tok, &text(path)?, n_eval, ctx.seq)?;
            (s, ctx.second_half(n_eval))
        };
        let reference = ctx.hidden(&seqs, &table, None, |_, _| None)?;
        let mut sec = format!(
            "### `{name}`: {} positions in {} sequences\n\n{TABLE_HEAD}",
            spans.iter().map(|s| s.1 - s.0).sum::<usize>(),
            seqs.len()
        );
        let id = ctx.head_weight(&table, false);
        let base = ctx.compare(&seqs, &reference, &ptable, &reference, &id, &spans);
        let _ = writeln!(sec, "{}", table_row("original", table.len() * 4, &base));
        drop(id);
        print!("{sec}");
        let mut tsv = String::new();
        let mut done = |label: &str, bytes: usize, s: &[Score], sec: &mut String| {
            let row = table_row(label, bytes, s);
            println!("{row}");
            let _ = writeln!(sec, "{row}");
            for (i, s) in s.iter().enumerate() {
                let _ = writeln!(
                    tsv,
                    "{name}\t{label}\t{i}\t{}\t{}\t{}\t{}\t{}",
                    s.n, s.nll_ref, s.nll, s.kl, s.same_top1
                );
            }
        };
        if one("--ablate").is_ok() {
            // Only one group quantized, everything else original.
            let c = &cands[first.min(cands.len() - 1)].1;
            let id = ctx.head_weight(&table, false);
            for (s, site) in SITES.iter().enumerate() {
                let h = ctx.hidden(&seqs, &table, None, |l, k| {
                    (k == s).then(|| &c.layers[l][k])
                })?;
                let r = ctx.compare(&seqs, &reference, &ptable, &h, &id, &spans);
                let b = c.layers.iter().map(|l| l[s].bytes()).sum();
                done(&format!("only {site}"), b, &r, &mut sec);
            }
            let h = ctx.hidden(&seqs, &c.embd.dense(), None, |_, _| None)?;
            let r = ctx.compare(&seqs, &reference, &ptable, &h, &id, &spans);
            done("only token_embd", c.embd.bytes(), &r, &mut sec);
            if let Some(hd) = &c.head {
                let w = ctx.head_weight(&hd.dense(), true);
                let r = ctx.compare(&seqs, &reference, &ptable, &reference, &w, &spans);
                done("only output", hd.bytes(), &r, &mut sec);
            }
        }
        for (label, c) in &cands {
            let e = c.embd.dense();
            let h = ctx.hidden(&seqs, &e, c.vecs.as_ref(), |l, s| Some(&c.layers[l][s]))?;
            let head = Weight {
                w: Packed::new(&c.head.as_ref().map_or(e, Data::dense), cfg.vocab, cfg.dim),
                q8: true,
            };
            let r = ctx.compare(&seqs, &reference, &ptable, &h, &head, &spans);
            done(label, c.bytes(), &r, &mut sec);
        }
        // The short text also goes through the real kernels, from the files just written.
        if name == "prompts" {
            for (label, path, bytes) in &written {
                let r = score_kernels(&ctx, path, &seqs, &reference, &ptable, &spans)?;
                done(&format!("{label} (integer kernels)"), *bytes, &r, &mut sec);
            }
        }
        eprintln!("{name}: {:.0} s", t.elapsed().as_secs_f64());
        report.push_str(&sec);
        report.push('\n');
        if let Ok(p) = one("--tsv") {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .and_then(|mut f| f.write_all(tsv.as_bytes()))
                .map_err(|e| format!("{:?}", e.kind()))?;
        }
    }
    if let Ok(p) = one("--out") {
        std::fs::write(p, report).map_err(|e| format!("{:?}", e.kind()))?;
    }
    Ok(())
}
