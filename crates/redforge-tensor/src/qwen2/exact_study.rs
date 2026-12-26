//! Cheap measurements that decide which output-preserving ideas deserve a kernel.
//! Everything here is test-only and needs the real model; it writes `exact_study.md`.

use super::*;
use crate::CpuSwarBackend;

/// Prompts of the parity report plus a few in other registers (held out from calibration).
const CALIB: [&str; 24] = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "Water boils at a temperature of",
    "The quick brown fox jumps over the",
    "The chemical symbol for gold is",
    "Monday, Tuesday, Wednesday,",
    "The author of Don Quixote is",
    "Rust is a programming language that",
    "Photosynthesis is the process by which",
    "The Great Wall of China was built to",
    "The opposite of hot is",
    "The human heart has four",
    "Python is a programming language created by",
    "The tallest mountain in the world is",
    "Ice melts when the temperature rises above",
    "Shakespeare wrote the play",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "{\"name\": \"Ana\", \"age\": 31, \"city\":",
    "La fotosíntesis es el proceso por el cual",
    "Il était une fois",
    "1. Apples\n2. Bananas\n3.",
    "Dear Sir or Madam, I am writing to",
    "SELECT name, COUNT(*) FROM users",
    "Once upon a time, in a small village,",
];
const HELD: [&str; 16] = [
    "The capital of Japan is",
    "The speed of light in a vacuum is about",
    "A triangle has three sides, and a square has",
    "The currency of the United Kingdom is the",
    "Gravity is the force that",
    "The Mona Lisa was painted by",
    "Electric cars are powered by",
    "The internet allows people to",
    "Dogs are known as man's best",
    "The Eiffel Tower is in",
    "El río más largo de América del Sur es",
    "Der schnellste Weg nach Hause ist",
    "fn main() {\n    let mut v = Vec::new();\n    for i in 0..10 {\n",
    "<html>\n<head>\n<title>",
    "The patient was admitted with symptoms of",
    "In 1969, the Apollo 11 mission",
];

fn entropy(h: &[u64]) -> f64 {
    let n: u64 = h.iter().sum();
    h.iter()
        .filter(|c| **c > 0)
        .map(|c| {
            let p = *c as f64 / n as f64;
            -p * p.log2()
        })
        .sum()
}

fn dequant(xq: &[Q8Block]) -> Vec<f32> {
    xq.iter()
        .flat_map(|b| {
            let d = f16_to_f32(b.d_bits);
            b.qs.iter().map(move |q| f32::from(*q) * d)
        })
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.as_chunks::<16>()
        .0
        .iter()
        .zip(b.as_chunks::<16>().0)
        .fold([0f32; 16], |mut s, (x, y)| {
            for i in 0..16 {
                s[i] += x[i] * y[i];
            }
            s
        })
        .iter()
        .map(|v| f64::from(*v))
        .sum()
}

fn par_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(v: &mut [T], unit: usize, f: F) {
    let th = std::thread::available_parallelism().map_or(1, |t| t.get());
    let rows = v.len() / unit;
    let per = rows.div_ceil(th).max(1);
    std::thread::scope(|s| {
        for (c, part) in v.chunks_mut(per * unit).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (r, row) in part.chunks_mut(unit).enumerate() {
                    f(c * per + r, row);
                }
            });
        }
    });
}

/// Orthonormal basis of the top-`k` directions of the second moment of `xs`, with eigenvalues.
fn basis(xs: &[Vec<f32>], k: usize) -> (Vec<Vec<f32>>, Vec<f64>) {
    let n = xs[0].len();
    let mut m = vec![0f32; n * n];
    par_chunks(&mut m, n, |i, row| {
        for x in xs {
            let a = x[i] / xs.len() as f32;
            for (r, v) in row.iter_mut().zip(x) {
                *r += a * v;
            }
        }
    });
    let mut seed = 7u64;
    let mut v: Vec<Vec<f32>> = (0..k)
        .map(|_| {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / 1.7e7 - 0.5
                })
                .collect()
        })
        .collect();
    for _ in 0..25 {
        let mut next = vec![0f32; k * n];
        par_chunks(&mut next, n, |i, out| {
            for (o, row) in out.iter_mut().zip(m.chunks(n)) {
                *o = dot(row, &v[i]) as f32;
            }
        });
        for (i, w) in next.chunks(n).enumerate() {
            v[i] = w.to_vec();
        }
        for i in 0..k {
            for _ in 0..2 {
                for j in 0..i {
                    let d = dot(&v[i], &v[j]) as f32;
                    let (a, b) = v.split_at_mut(i);
                    for (x, y) in b[0].iter_mut().zip(&a[j]) {
                        *x -= d * y;
                    }
                }
            }
            let nn = dot(&v[i], &v[i]).sqrt().max(1e-30) as f32;
            v[i].iter_mut().for_each(|x| *x /= nn);
        }
    }
    let lam = v
        .iter()
        .map(|e| xs.iter().map(|x| dot(x, e).powi(2)).sum::<f64>() / xs.len() as f64)
        .collect();
    (v, lam)
}

fn run(
    m: &Qwen2Model,
    tok: &Tokenizer,
    text: &str,
    n_new: usize,
    obs: &mut Observer<'_>,
) -> (Vec<usize>, usize, Vec<Vec<f32>>) {
    let b = CpuSwarBackend;
    let mut ids = tok.encode(text).unwrap();
    let np = ids.len();
    let mut cache = m.new_cache(np + n_new);
    let mut hs = Vec::new();
    let head = m.output.as_ref().unwrap_or(&m.embd);
    let mut p = 0;
    while p < ids.len() && p < np + n_new - 1 {
        let h = m
            .forward_hidden(
                ids[p],
                &mut cache,
                Path::Optimized(&b),
                None,
                Some(&mut *obs),
            )
            .unwrap();
        p += 1;
        if p == ids.len() {
            let mut l = vec![0f32; m.cfg.vocab];
            head.matvec(&h, None, Path::Optimized(&b), &mut l);
            ids.push(argmax(&l));
        }
        hs.push(h);
    }
    (ids, np, hs)
}

#[derive(Default, Clone)]
struct SiteStat {
    n: u64,
    zero: u64,
    zero_blocks: u64,
    blocks: u64,
    same: u64,
    same_n: u64,
    same_blocks: u64,
    small: u64,
}

#[test]
#[ignore = "needs models/real.gguf"]
fn real_exact_study() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let Ok(file) = std::fs::File::open(root.join("models/real.gguf")) else {
        println!("models/real.gguf not found; skipping");
        return;
    };
    let lim = GgufLimits::default();
    let mut r = std::io::BufReader::new(file);
    let g = GgufFile::read_header(&mut r, &lim).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let m = Qwen2Model::load(&g, &mut r, &lim).unwrap();
    let mut out = String::from("# Exact-output study\n\n");
    let say = |out: &mut String, s: String| {
        println!("{s}");
        out.push_str(&s);
        out.push('\n');
    };

    // ---- 1. entropy of the weights -------------------------------------------------------
    say(
        &mut out,
        "## Weight entropy (bits per 4-bit weight, order 0)\n".into(),
    );
    let names = ["wq", "wk", "wv", "wo", "gate", "up", "down"];
    let mut tot = [0u64; 16];
    for (s, name) in names.iter().enumerate() {
        let mut h = [0u64; 16];
        let (mut col_h, mut pair) = (0f64, vec![0u64; 256]);
        for l in &m.layers {
            let mat = [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down][s];
            if let Matrix::Q4_0 { blocks, cols, .. } = mat {
                let mut per_col = vec![[0u64; 16]; *cols];
                for (bi, b) in blocks.iter().enumerate() {
                    let base = bi % (cols / 32) * 32;
                    for (j, q) in b.qs.iter().enumerate() {
                        per_col[base + j][usize::from(q & 15)] += 1;
                        per_col[base + 16 + j][usize::from(q >> 4)] += 1;
                        pair[usize::from(*q)] += 1;
                    }
                }
                for c in &per_col {
                    for (a, b) in h.iter_mut().zip(c) {
                        *a += b;
                    }
                }
                col_h += per_col.iter().map(|c| entropy(c)).sum::<f64>() / *cols as f64;
            }
        }
        for (a, b) in tot.iter_mut().zip(&h) {
            *a += b;
        }
        say(
            &mut out,
            format!(
                "- {name}: {:.3}; given the column (table cost ignored): {:.3}; pairs /2: {:.3}",
                entropy(&h),
                col_h / m.cfg.n_layer as f64,
                entropy(&pair) / 2.0
            ),
        );
    }
    say(&mut out, format!("- all layers: {:.3}", entropy(&tot)));

    // ---- 2. twin tables --------------------------------------------------------------------
    let (Some(Matrix::Q8_0 { rows, cols, raw }), Matrix::Q4_0 { blocks: eb, .. }) =
        (&m.output, &m.embd)
    else {
        panic!("expected a Q8_0 head and a Q4_0 embedding");
    };
    let (rows, cols) = (*rows, *cols);
    let nb = cols / 32;
    let rb = nb * 34;
    {
        let (mut h8, mut joint) = ([0u64; 256], vec![0u64; 256 * 16]);
        let (mut wrong, mut d_same, mut n) = (0u64, 0u64, 0u64);
        let (mut num, mut da, mut db) = (0f64, 0f64, 0f64);
        for (b8, b4) in raw.as_chunks::<34>().0.iter().zip(eb) {
            let d8 = f16_to_f32(u16::from_le_bytes([b8[0], b8[1]]));
            let d4 = f16_to_f32(b4.d_bits);
            let big = b8[2..].iter().map(|v| *v as i8).fold(0i8, |a, v| {
                if v.unsigned_abs() > a.unsigned_abs() {
                    v
                } else {
                    a
                }
            });
            let pd = f32::from(big) * d8 / -8.0;
            d_same += u64::from(crate::f32_to_f16(pd).abs_diff(b4.d_bits) <= 1);
            for j in 0..32 {
                let q8 = b8[2 + j] as i8;
                let q4 = if j < 16 {
                    b4.qs[j] & 15
                } else {
                    b4.qs[j - 16] >> 4
                };
                let pred = if d4 != 0.0 {
                    (f32::from(q8) * d8 / d4 + 8.5).clamp(0.0, 15.0) as u8
                } else {
                    q4
                };
                wrong += u64::from(pred != q4);
                n += 1;
                h8[usize::from(q8 as u8)] += 1;
                joint[usize::from(q8 as u8) * 16 + usize::from(q4)] += 1;
                let (a, b) = (
                    f64::from(q8) * f64::from(d8),
                    (f64::from(q4) - 8.0) * f64::from(d4),
                );
                num += a * b;
                da += a * a;
                db += b * b;
            }
        }
        say(
            &mut out,
            format!(
                "\n## Head Q8_0 and embedding Q4_0\n\n- cosine {:.6}\n- head entropy {:.3} bits/weight\n- Q4 nibble mispredicted from the Q8 value: {:.4}%\n- Q4 scale predicted within 1 f16 ulp: {:.2}% of blocks",
                num / (da * db).sqrt(),
                entropy(&h8),
                100.0 * wrong as f64 / n as f64,
                100.0 * d_same as f64 / (rows * nb) as f64
            ),
        );
    }

    // ---- 3. activations: zeros and repeats between consecutive tokens -----------------------
    let mut st = vec![SiteStat::default(); 4 * m.cfg.n_layer];
    let mut prev: Vec<Option<Vec<Q8Block>>> = vec![None; 4 * m.cfg.n_layer];
    let mut calib_h = Vec::new();
    let mut held_h = Vec::new();
    let (mut passes, mut toks, mut draft_ok, mut draft_n) = (0usize, 0usize, 0usize, 0usize);
    let t0 = std::time::Instant::now();
    let mut n_fw = 0usize;
    for (pi, text) in CALIB.iter().chain(&HELD).enumerate() {
        prev.iter_mut().for_each(|p| *p = None);
        let mut obs = |l: usize, s: usize, x: &mut [f32]| {
            if s > 3 {
                return;
            }
            let q = quantize_row_q8_0(x);
            let e = &mut st[l * 4 + s];
            for b in &q {
                let z = b.qs.iter().filter(|v| **v == 0).count() as u64;
                e.zero += z;
                e.small += b.qs.iter().filter(|v| v.unsigned_abs() <= 2).count() as u64;
                e.n += 32;
                e.blocks += 1;
                e.zero_blocks += u64::from(z == 32);
            }
            if let Some(p) = &prev[l * 4 + s] {
                for (a, b) in p.iter().zip(&q) {
                    e.same += a.qs.iter().zip(&b.qs).filter(|(x, y)| x == y).count() as u64;
                    e.same_n += 32;
                    e.same_blocks += u64::from(a == b);
                }
            }
            prev[l * 4 + s] = Some(q);
        };
        let (ids, np, hs) = run(&m, &tok, text, 24, &mut obs);
        n_fw += hs.len();
        // Every position is a valid query; only the decode ones are scored on held-out prompts.
        if pi < CALIB.len() {
            calib_h.extend(hs);
        } else {
            held_h.extend(hs.into_iter().skip(np - 1).step_by(2));
        }
        // Draft from the text itself: longest n-gram (3..1) suffix match, up to 4 tokens.
        let mut p = np;
        while p < ids.len() {
            let mut d: &[usize] = &[];
            for n in (1..=3usize).rev() {
                if p <= n {
                    continue;
                }
                let key = &ids[p - n..p];
                if let Some(at) = (0..p - n).rev().find(|a| ids[*a..a + n] == *key) {
                    d = &ids[at + n..(at + n + 4).min(p)];
                    break;
                }
            }
            let ok = d.iter().zip(&ids[p..]).take_while(|(a, b)| a == b).count();
            draft_n += d.len();
            draft_ok += ok;
            let adv = (ok + 1).min(ids.len() - p);
            passes += 1;
            toks += adv;
            p += adv;
        }
    }
    say(
        &mut out,
        format!(
            "\n## Activations after Q8_0 quantization ({n_fw} forwards, {:.0} ms each without head)\n\n| site | q = 0 | abs(q) <= 2 | all-zero blocks | same q as previous token | identical blocks |\n|---|---|---|---|---|---|",
            1e3 * t0.elapsed().as_secs_f64() / n_fw as f64
        ),
    );
    for s in 0..4 {
        let mut a = SiteStat::default();
        let (mut lo, mut hi) = (1f64, 0f64);
        for l in 0..m.cfg.n_layer {
            let e = &st[l * 4 + s];
            a.n += e.n;
            a.zero += e.zero;
            a.small += e.small;
            a.blocks += e.blocks;
            a.zero_blocks += e.zero_blocks;
            a.same += e.same;
            a.same_n += e.same_n;
            a.same_blocks += e.same_blocks;
            let z = e.zero as f64 / e.n as f64;
            lo = lo.min(z);
            hi = hi.max(z);
        }
        let pc = |x: u64, y: u64| 100.0 * x as f64 / y.max(1) as f64;
        say(
            &mut out,
            format!(
                "| {} | {:.2}% (layers {:.1}-{:.1}%) | {:.2}% | {:.3}% | {:.2}% | {:.3}% |",
                ["attn q/k/v", "attn_output", "ffn gate/up", "ffn_down"][s],
                pc(a.zero, a.n),
                100.0 * lo,
                100.0 * hi,
                pc(a.small, a.n),
                pc(a.zero_blocks, a.blocks),
                pc(a.same, a.same_n),
                pc(a.same_blocks, a.same_n / 32)
            ),
        );
    }
    say(
        &mut out,
        format!(
            "\n## Drafts from the text already seen (n-gram 3..1, up to 4 tokens)\n\n- {toks} tokens in {passes} passes: {:.3} tokens per pass; {draft_ok}/{draft_n} drafted tokens accepted",
            toks as f64 / passes as f64
        ),
    );

    // ---- 4. exact skipping in the head ------------------------------------------------------
    let b = CpuSwarBackend;
    let head = m.output.as_ref().unwrap();
    let t1 = std::time::Instant::now();
    let mut exact: Vec<Vec<f32>> = Vec::new();
    for h in &held_h {
        let mut l = vec![0f32; rows];
        head.matvec(h, None, Path::Optimized(&b), &mut l);
        exact.push(l);
    }
    say(
        &mut out,
        format!(
            "\n## Head: rows a bound cannot discard ({} held-out decode positions, {} calibration states, {:.1} ms per full head)\n",
            held_h.len(),
            calib_h.len(),
            1e3 * t1.elapsed().as_secs_f64() / held_h.len() as f64
        ),
    );
    let xs: Vec<Vec<f32>> = held_h
        .iter()
        .map(|h| dequant(&quantize_row_q8_0(h)))
        .collect();
    let cal: Vec<Vec<f32>> = calib_h
        .iter()
        .map(|h| dequant(&quantize_row_q8_0(h)))
        .collect();
    const K: usize = 128;
    let (v, lam) = basis(&cal, K);
    let e_tot = cal.iter().map(|x| dot(x, x)).sum::<f64>() / cal.len() as f64;
    let e_held = xs.iter().map(|x| dot(x, x)).sum::<f64>() / xs.len() as f64;
    let cap: Vec<f64> = [1usize, 4, 16, 64, 128]
        .iter()
        .map(|k| {
            xs.iter()
                .map(|x| v[..*k].iter().map(|e| dot(x, e).powi(2)).sum::<f64>())
                .sum::<f64>()
                / xs.len() as f64
                / e_held
        })
        .collect();
    say(
        &mut out,
        format!("- energy of held-out states captured by top 1/4/16/64/128 directions: {cap:.3?}"),
    );
    {
        // Largest single-column energies.
        let mut ce: Vec<(f64, usize)> = (0..cols)
            .map(|c| {
                (
                    xs.iter().map(|x| f64::from(x[c]).powi(2)).sum::<f64>()
                        / xs.len() as f64
                        / e_held,
                    c,
                )
            })
            .collect();
        ce.sort_by(|a, b| b.0.total_cmp(&a.0));
        say(&mut out, format!("- top column energies: {:?}", &ce[..6]));
        let (mut top, mut cs) = (0f64, 0f64);
        for (l, x) in exact.iter().zip(&xs) {
            let a = argmax(l);
            top += f64::from(l[a]);
            let mut w = vec![0f32; cols];
            head.row(a, &mut w);
            cs += f64::from(l[a]) / (dot(&w, &w) * dot(x, x)).sqrt();
        }
        say(
            &mut out,
            format!(
                "- mean top logit {:.2}, mean cosine of the winning row {:.3}",
                top / exact.len() as f64,
                cs / exact.len() as f64
            ),
        );
    }
    say(
        &mut out,
        "\nRows left after the sketch pass (mean / median / p95 / max). `plain` = one norm per row; `K0+Kw` = K0 projections stored per row, Kw directions whitened into one norm.\n\n| sketch | RMS error vs row | bound | greedy | top-40 | min-p 0.05 |\n|---|---|---|---|---|---|".into(),
    );
    for sk in [2usize, 3, 5] {
        // 0..=4: top 1..5 bits of the Q8 integer with the best centre per block; 5: Q4_0 twin.
        let mut s_row = vec![0f32; rows * cols];
        par_chunks(&mut s_row, cols, |i, o| {
            if sk == 5 {
                m.embd.row(i, o);
                return;
            }
            let bits = sk as u32 + 1;
            for (bi, b8) in raw[i * rb..(i + 1) * rb]
                .as_chunks::<34>()
                .0
                .iter()
                .enumerate()
            {
                let d = f16_to_f32(u16::from_le_bytes([b8[0], b8[1]]));
                // Reconstruct every cell by its mean over the row block (shared across cells of
                // equal magnitude by a two-parameter fit for the 1-bit sketch).
                let step = 1i32 << (8 - bits);
                let mean_abs = b8[2..].iter().map(|q| (*q as i8 as f32).abs()).sum::<f32>() / 32.0;
                for (j, q) in b8[2..].iter().enumerate() {
                    let q = i32::from(*q as i8);
                    let cell = q.div_euclid(step) * step;
                    let c = if bits == 1 {
                        if cell >= 0 { mean_abs } else { -mean_abs }
                    } else {
                        cell as f32 + (step - 1) as f32 / 2.0
                    };
                    o[bi * 32 + j] = c * d;
                }
            }
        });
        // Per row: residual projections (K) and residual norm^2.
        let mut proj = vec![0f32; rows * (K + 1)];
        par_chunks(&mut proj, K + 1, |i, o| {
            let mut w = vec![0f32; cols];
            head.row(i, &mut w);
            for (a, s) in w.iter_mut().zip(&s_row[i * cols..(i + 1) * cols]) {
                *a -= s;
            }
            for (p, e) in o.iter_mut().zip(&v) {
                *p = dot(&w, e) as f32;
            }
            o[K] = dot(&w, &w) as f32;
        });
        let res: f64 = (0..rows).map(|i| f64::from(proj[i * (K + 1) + K])).sum();
        let all: f64 = (0..rows)
            .step_by(16)
            .map(|i| {
                let mut w = vec![0f32; cols];
                head.row(i, &mut w);
                dot(&w, &w)
            })
            .sum::<f64>()
            * 16.0;
        let rel = (res / all).sqrt();
        for (k0, kw) in [(0usize, 0usize), (4, 0), (8, 0), (16, 0), (32, 0), (64, 0)] {
            let sig2 =
                ((e_tot - lam[..k0 + kw].iter().sum::<f64>()) / (cols - k0 - kw) as f64).max(1e-9);
            let mut counts: [Vec<usize>; 3] = Default::default();
            for (x, l) in xs.iter().zip(&exact) {
                let c: Vec<f64> = v.iter().map(|e| dot(x, e)).collect();
                let rest = dot(x, x) - c[..k0 + kw].iter().map(|a| a * a).sum::<f64>();
                let xn = (c[k0..k0 + kw]
                    .iter()
                    .zip(&lam[k0..])
                    .map(|(a, l)| a * a / l.max(sig2))
                    .sum::<f64>()
                    + rest.max(0.0) / sig2)
                    .sqrt();
                let mut ub = vec![0f32; rows];
                par_chunks(&mut ub, 1, |i, o| {
                    let p = &proj[i * (K + 1)..(i + 1) * (K + 1)];
                    let mut left = f64::from(p[K]);
                    let mut add = 0f64;
                    let mut wn = 0f64;
                    for j in 0..k0 + kw {
                        let pj = f64::from(p[j]);
                        left -= pj * pj;
                        if j < k0 {
                            add += pj * c[j];
                        } else {
                            wn += pj * pj * lam[j].max(sig2);
                        }
                    }
                    wn += left.max(0.0) * sig2;
                    o[0] = (dot(&s_row[i * cols..(i + 1) * cols], x) + add + wn.sqrt() * xn) as f32;
                });
                let mut sorted = l.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                for (z, thr) in [sorted[0], sorted[39], sorted[0] + (0.05f32).ln()]
                    .iter()
                    .enumerate()
                {
                    counts[z].push(ub.iter().filter(|u| **u + 1e-3 >= *thr).count());
                }
            }
            let f = |v: &mut Vec<usize>| {
                v.sort_unstable();
                format!(
                    "{:.0} / {} / {} / {}",
                    v.iter().sum::<usize>() as f64 / v.len() as f64,
                    v[v.len() / 2],
                    v[v.len() * 95 / 100],
                    v[v.len() - 1]
                )
            };
            let [a, b2, c3] = &mut counts;
            let line = format!(
                "| {} | {:.1}% | {} | {} | {} | {} |",
                [
                    "1 bit",
                    "2 bits",
                    "3 bits",
                    "4 bits",
                    "5 bits",
                    "Q4_0 embedding twin"
                ][sk],
                100.0 * rel,
                if k0 + kw == 0 {
                    "plain".into()
                } else {
                    format!("{k0}+{kw}")
                },
                f(a),
                f(b2),
                f(c3)
            );
            say(&mut out, line);
        }
        std::fs::write(root.join("exact_study.md"), &out).unwrap();
    }
}

fn load_real() -> Option<(Qwen2Model, Tokenizer, std::path::PathBuf)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let Ok(file) = std::fs::File::open(root.join("models/real.gguf")) else {
        println!("models/real.gguf not found; skipping");
        return None;
    };
    let lim = GgufLimits::default();
    let mut r = std::io::BufReader::new(file);
    let g = GgufFile::read_header(&mut r, &lim).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    Some((Qwen2Model::load(&g, &mut r, &lim).unwrap(), tok, root))
}

/// Ideas that need whole forwards: drafting from an early layer, dead attention weights, and the
/// lossy options with their quality cost (teacher-forced on the current path's own greedy text).
#[test]
#[ignore = "needs models/real.gguf"]
fn real_exact_extras() {
    let Some((m, tok, root)) = load_real() else {
        return;
    };
    let b = crate::wide::CpuWideBackend;
    let path = Path::Optimized(&b);
    let nl = m.cfg.n_layer;
    let texts = std::fs::read_to_string(root.join("tools/lean_head/prompts.tsv")).unwrap();
    let mut out = String::from("# Extras\n\n");
    // Base run: greedy text, NLL, early-layer agreement and attention weights.
    const EARLY: [usize; 7] = [8, 12, 16, 18, 20, 22, 23];
    let mut seqs: Vec<(Vec<usize>, usize)> = Vec::new();
    let mut agree = [0usize; EARLY.len()];
    let mut dec = 0usize;
    let (mut base_nll, mut base_top, mut n_pos) = (0f64, Vec::new(), 0usize);
    let (mut att, mut att_n) = ([0u64; 4], 0u64);
    for (i, line) in texts.lines().enumerate() {
        // Every fifth fact plus all the structured prompts.
        if i < 50 && i % 5 != 0 {
            continue;
        }
        let mut f = line.splitn(3, '\t');
        let (_, n) = (
            f.next(),
            f.next().unwrap().parse::<usize>().unwrap().min(40),
        );
        let text = f.next().unwrap().replace("\\n", "\n");
        let mut ids = tok.encode(&text).unwrap();
        let np = ids.len();
        let mut cache = m.new_cache(np + n);
        for p in 0..np + n - 1 {
            let mut mid: Vec<Vec<f32>> = Vec::new();
            let h = m
                .forward_hidden(
                    ids[p],
                    &mut cache,
                    path,
                    None,
                    Some(&mut |l, s, x: &mut [f32]| {
                        if s == 4 && EARLY.contains(&l) {
                            mid.push(x.to_vec());
                        }
                        if s == 5 && x.len() > 32 {
                            att_n += x.len() as u64;
                            for v in x.iter() {
                                att[0] += u64::from(*v == 0.0);
                                att[1] += u64::from(*v < 1e-8);
                                att[2] += u64::from(*v < 1e-4);
                                att[3] += u64::from(*v < 1e-3);
                            }
                        }
                    }),
                )
                .unwrap();
            let l = m.head_logits(&h, path, None).unwrap();
            let top = argmax(&l);
            if p + 1 >= np {
                ids.push(top);
                dec += 1;
                // Decode positions only, every other one, to keep the run short.
                if p % 2 == 0 {
                    for (a, x) in agree.iter_mut().zip(&mid) {
                        let mut y = vec![0f32; m.cfg.dim];
                        rmsnorm(x, &m.out_norm, m.cfg.rms_eps, &mut y);
                        *a += usize::from(argmax(&m.head_logits(&y, path, None).unwrap()) == top);
                    }
                }
            }
            base_nll += nll(&l, ids[p + 1]);
            base_top.push(top);
            n_pos += 1;
        }
        seqs.push((ids, np));
    }
    let probes = seqs
        .iter()
        .map(|(s, np)| (np - 1..s.len() - 1).filter(|p| p % 2 == 0).count())
        .sum::<usize>();
    out.push_str(&format!(
        "Sequences {}, positions {n_pos}, decode positions {dec}.\n\n## Same token already at layer L (draft from the model's own early layers)\n\n",
        seqs.len()
    ));
    for (l, a) in EARLY.iter().zip(&agree) {
        out.push_str(&format!(
            "- after layer {} of {nl}: {:.1}%\n",
            l + 1,
            100.0 * *a as f64 / probes as f64
        ));
    }
    out.push_str(&format!(
        "\n## Attention weights (contexts over 32 tokens)\n\n- exactly 0: {:.4}%; < 1e-8: {:.3}%; < 1e-4: {:.2}%; < 1e-3: {:.2}%\n",
        100.0 * att[0] as f64 / att_n as f64,
        100.0 * att[1] as f64 / att_n as f64,
        100.0 * att[2] as f64 / att_n as f64,
        100.0 * att[3] as f64 / att_n as f64
    ));
    println!("{out}");

    // Lossy options. Site 3 is the ffn_down input: zeroing it saves that column of ffn_down.
    out.push_str("\n## Lossy options, off by default (perplexity over the same tokens)\n\n| option | work skipped | perplexity | same argmax |\n|---|---|---|---|\n");
    out.push_str(&format!(
        "| none | 0 | {:.4} | 100% |\n",
        (base_nll / n_pos as f64).exp()
    ));
    println!("base perplexity {:.4}", (base_nll / n_pos as f64).exp());
    #[derive(Clone, Copy)]
    enum Lossy {
        Ffn(f32),
        SkipLayer(usize),
    }
    for o in [
        Lossy::Ffn(1.5),
        Lossy::Ffn(4.0),
        Lossy::Ffn(8.0),
        Lossy::Ffn(16.0),
        Lossy::SkipLayer(6),
        Lossy::SkipLayer(12),
        Lossy::SkipLayer(18),
    ] {
        let (mut nl_sum, mut same, mut at) = (0f64, 0usize, 0usize);
        let (mut zero, mut cells) = (0u64, 0u64);
        for (ids, _) in &seqs {
            let mut cache = m.new_cache(ids.len());
            let mut before = vec![0f32; m.cfg.dim];
            for p in 0..ids.len() - 1 {
                let h = m
                    .forward_hidden(
                        ids[p],
                        &mut cache,
                        path,
                        None,
                        Some(&mut |l, s, x: &mut [f32]| match o {
                            Lossy::Ffn(t) if s == 3 => {
                                for b in x.chunks_mut(32) {
                                    let top = b.iter().fold(0f32, |a, v| a.max(v.abs()));
                                    let cut = top / 127.0 * t;
                                    for v in b.iter_mut() {
                                        if v.abs() < cut {
                                            *v = 0.0;
                                            zero += 1;
                                        }
                                    }
                                }
                                cells += x.len() as u64;
                            }
                            Lossy::SkipLayer(k) if s == 4 && l + 1 == k => {
                                before.copy_from_slice(x)
                            }
                            Lossy::SkipLayer(k) if s == 4 && l == k => x.copy_from_slice(&before),
                            _ => {}
                        }),
                    )
                    .unwrap();
                let l = m.head_logits(&h, path, None).unwrap();
                nl_sum += nll(&l, ids[p + 1]);
                same += usize::from(argmax(&l) == base_top[at]);
                at += 1;
            }
        }
        let (name, saved) = match o {
            Lossy::Ffn(t) => (
                format!("ffn_down input below {t}/127 of its block maximum set to 0"),
                format!(
                    "{:.1}% of ffn_down columns",
                    100.0 * zero as f64 / cells as f64
                ),
            ),
            Lossy::SkipLayer(k) => (format!("skip layer {k}"), "4.2% of the layers".into()),
        };
        let row = format!(
            "| {name} | {saved} | {:.4} | {:.2}% |\n",
            (nl_sum / n_pos as f64).exp(),
            100.0 * same as f64 / n_pos as f64
        );
        print!("{row}");
        out.push_str(&row);
    }
    // The sketch alone, without checking any row.
    let (mut hit, mut n) = (0usize, 0usize);
    for (ids, _) in seqs.iter().step_by(2) {
        let mut cache = m.new_cache(ids.len());
        for id in &ids[..ids.len() - 1] {
            let h = m.forward_hidden(*id, &mut cache, path, None, None).unwrap();
            let mut l = vec![0f32; m.cfg.vocab];
            m.embd.matvec(&h, None, path, &mut l);
            let full = m.head_logits(&h, path, None).unwrap();
            hit += usize::from(argmax(&l) == argmax(&full));
            n += 1;
        }
    }
    let row = format!(
        "| head replaced by the Q4_0 embedding table, no check | the whole Q8_0 head | n/a | {:.2}% |\n",
        100.0 * hit as f64 / n as f64
    );
    print!("{row}");
    out.push_str(&row);
    std::fs::write(root.join("exact_extras.md"), &out).unwrap();
}

/// Which experts to keep in RAM: LRU hit rate on the synthetic MoE model. Its weights are random,
/// so routing has no topic structure; a real MoE file is needed for a figure that transfers.
#[test]
fn tiny_moe_expert_cache_hit_rate() {
    use crate::{ComputeBackend, TinyHybridMoeModel};
    let b = CpuSwarBackend;
    let m = TinyHybridMoeModel::deterministic(7);
    let mut trace: Vec<Vec<u32>> = Vec::new();
    let mut seed = 99u64;
    for _ in 0..4000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let t = (seed >> 33) as usize % m.vocab;
        let h = &m.embed_i8[t * m.dim..(t + 1) * m.dim];
        let q: Vec<Q8Block> = h
            .as_chunks::<32>()
            .0
            .iter()
            .map(|c| Q8Block {
                d_bits: crate::f32_to_f16(1.0 / 64.0),
                qs: *c,
            })
            .collect();
        let mut l = vec![0f32; m.num_experts];
        b.matvec_q4_0(m.num_experts, m.dim / 32, &m.router_w_q4, &q, &mut l);
        trace.push(b.moe_topk_router(&l, m.top_k).iter().map(|e| e.0).collect());
    }
    let mut last = 0.0;
    for cap in m.top_k..=m.num_experts {
        let (mut lru, mut hit, mut n): (Vec<u32>, usize, usize) = (Vec::new(), 0, 0);
        for step in &trace {
            for e in step {
                n += 1;
                if let Some(i) = lru.iter().position(|x| x == e) {
                    lru.remove(i);
                    hit += 1;
                }
                lru.push(*e);
                if lru.len() > cap {
                    lru.remove(0);
                }
            }
        }
        let r = hit as f64 / n as f64;
        println!(
            "{cap}/{} experts in RAM: {:.1}% hits",
            m.num_experts,
            100.0 * r
        );
        assert!(r >= last, "LRU hit rate must grow with its capacity");
        last = r;
    }
    assert!(last > 0.99);
}
