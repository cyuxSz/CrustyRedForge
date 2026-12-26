//! Greedy decoding of `tools/lean_head/prompts.tsv` with the LM head in RAM or left on disk.
//!
//! `lean_head MODEL PROMPTS [--head ram|lean] [--kernel swar|wide] [--dirs FILE] [--k N]
//!  [--threads N] [--save-dirs FILE] [--tokens OUT] [--every N]`
//!
//! One process per configuration, so the RSS figures belong to it alone. `--save-dirs` computes
//! the directions from a built-in text and exits; the file only changes speed, never the tokens.

use redforge_tensor::gguf::{GgufFile, GgufLimits};
use redforge_tensor::qwen2::lean_head::{FileRows, LeanHead, directions, states};
use redforge_tensor::qwen2::{Path, Qwen2Model, Tokenizer, argmax, with_pool};
use redforge_tensor::wide::CpuWideBackend;
use redforge_tensor::{ComputeBackend, CpuSwarBackend};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const CALIBRATION: &str = "The river runs south for two hundred miles before it meets the sea. \
def total(items):\n    return sum(i.price for i in items)\n{\"id\": 7, \"tags\": [\"a\", \"b\"]}\n\
El tren sale a las ocho y llega al mediodía. 1. Bread\n2. Milk\n3. Eggs\n\
Q: What is 12 times 3?\nA: 36. Dear Dr. Lee, thank you for your letter of March 4.";

fn status_mib(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let l = s.lines().find(|l| l.starts_with(key))?;
            l.split_whitespace().nth(1)?.parse::<f64>().ok()
        })
        .map_or(f64::NAN, |k| k / 1024.0)
}

fn disk_reads() -> u64 {
    std::fs::read_to_string("/proc/self/io")
        .ok()
        .and_then(|s| {
            let l = s.lines().find(|l| l.starts_with("read_bytes:"))?;
            l.split_whitespace().nth(1)?.parse().ok()
        })
        .unwrap_or(0)
}

/// Longest-suffix n-gram draft (3, 2, 1) from the text seen so far; returns (passes, tokens).
fn draft_passes(ids: &[usize], prompt: usize, max: usize) -> (usize, usize) {
    let (mut p, mut passes) = (prompt, 0);
    while p < ids.len() {
        let mut draft: &[usize] = &[];
        for n in (1..=3usize.min(p - 1)).rev() {
            let key = &ids[p - n..p];
            if let Some(at) = (0..p - n).rev().find(|a| ids[*a..a + n] == *key) {
                draft = &ids[at + n..(at + n + max).min(p)];
                break;
            }
        }
        let ok = draft
            .iter()
            .zip(&ids[p..])
            .take_while(|(a, b)| a == b)
            .count();
        p += ok + 1;
        passes += 1;
    }
    (passes, ids.len() - prompt)
}

fn main() -> Res<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("missing MODEL")?;
    let prompts = args.next().ok_or("missing PROMPTS")?;
    let mut opt: BTreeMap<String, String> = BTreeMap::new();
    while let Some(k) = args.next() {
        let v = args.next().ok_or_else(|| format!("{k} needs a value"))?;
        opt.insert(k, v);
    }
    let get = |k: &str, d: &str| opt.get(k).cloned().unwrap_or_else(|| d.to_string());
    let lean = get("--head", "ram") == "lean";
    let k: usize = get("--k", "8").parse()?;
    let threads: usize = get("--threads", "0").parse()?;
    let every: usize = get("--every", "1").parse::<usize>()?.max(1);
    let wide = CpuWideBackend;
    let swar = CpuSwarBackend;
    let backend: &dyn ComputeBackend = match get("--kernel", "swar").as_str() {
        "wide" => &wide,
        _ => &swar,
    };
    let path = Path::Optimized(backend);

    let t0 = Instant::now();
    let lim = GgufLimits::default();
    let mut r = std::io::BufReader::new(std::fs::File::open(&model)?);
    let g = GgufFile::read_header(&mut r, &lim)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let m = if lean {
        Qwen2Model::load_without_head(&g, &mut r, &lim)?
    } else {
        Qwen2Model::load(&g, &mut r, &lim)?
    };
    let load = t0.elapsed();

    if let Some(out) = opt.get("--save-dirs") {
        let xs = states(&m, &tok.encode(CALIBRATION)?, path)?;
        let v = directions(&xs, k);
        let bytes: Vec<u8> = v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(out, bytes)?;
        println!("{} directions from {} states", v.len(), xs.len());
        return Ok(());
    }

    let t0 = Instant::now();
    let head = if lean {
        let dirs = match opt.get("--dirs") {
            Some(f) => {
                let vals: Vec<f32> = std::fs::read(f)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                vals.chunks_exact(m.cfg.dim)
                    .take(k)
                    .map(<[f32]>::to_vec)
                    .collect()
            }
            None => Vec::new(),
        };
        let (src, rows, cols) = FileRows::open(&g, std::fs::File::open(&model)?)?;
        Some(LeanHead::build(src, rows, cols, m.embedding(), dirs)?)
    } else {
        None
    };
    let build = t0.elapsed();
    let rss_ready = status_mib("RssAnon:");

    let text = std::fs::read_to_string(&prompts)?;
    let (mut layers, mut heads) = (Duration::ZERO, Duration::ZERO);
    let (mut fw, mut decoded, mut full) = (0usize, 0usize, 0usize);
    let mut reads: Vec<usize> = Vec::new();
    let mut drafts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut dump = String::new();
    let io0 = disk_reads();
    let wall = Instant::now();
    with_pool(threads, |pool| -> Res<()> {
        for line in text.lines().step_by(every) {
            let mut f = line.splitn(3, '\t');
            let (kind, n) = (f.next().unwrap_or(""), f.next().unwrap_or("0"));
            let n: usize = n.parse()?;
            let raw = f.next().ok_or("bad prompt line")?;
            let prompt = raw.replace("\\n", "\n").replace("\\\\", "\\");
            let mut ids = tok.encode(&prompt)?;
            let np = ids.len();
            let mut cache = m.new_cache(np + n);
            for p in 0..np + n - 1 {
                let t = Instant::now();
                let last = p + 1 >= np;
                if last && head.is_none() {
                    // The path as it stands today, head included.
                    let h = m.forward_hidden(ids[p], &mut cache, path, Some(pool), None)?;
                    layers += t.elapsed();
                    let t = Instant::now();
                    ids.push(argmax(&m.head_logits(&h, path, Some(pool))?));
                    heads += t.elapsed();
                    decoded += 1;
                } else {
                    let h = m.forward_hidden(ids[p], &mut cache, path, Some(pool), None)?;
                    layers += t.elapsed();
                    if let (true, Some(l)) = (last, &head) {
                        let t = Instant::now();
                        let (id, s) = l.greedy(&h)?;
                        heads += t.elapsed();
                        ids.push(id);
                        reads.push(s.rows_read);
                        full += usize::from(s.full_scan);
                        decoded += 1;
                    }
                }
                fw += 1;
            }
            let (passes, toks) = draft_passes(&ids, np, 4);
            let e = drafts.entry(kind.to_string()).or_default();
            *e = (e.0 + passes, e.1 + toks);
            let s: Vec<String> = ids.iter().map(ToString::to_string).collect();
            dump.push_str(&s.join(" "));
            dump.push('\n');
        }
        Ok(())
    })?;
    let wall = wall.elapsed();
    if let Some(f) = opt.get("--tokens") {
        std::fs::write(f, &dump)?;
    }
    reads.sort_unstable();
    let mean = reads.iter().sum::<usize>() as f64 / reads.len().max(1) as f64;
    let at = |q: usize| {
        reads
            .get(reads.len().saturating_sub(1) * q / 100)
            .copied()
            .unwrap_or(0)
    };
    let ms = |d: Duration, n: usize| 1e3 * d.as_secs_f64() / n.max(1) as f64;
    println!(
        "| {} | {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.0} / {} / {} / {} | {full} | {:.1} | {:.2} / {:.2} |",
        if lean {
            format!("disk, k={k}")
        } else {
            "RAM".into()
        },
        backend.name(),
        (m.resident_bytes() + head.as_ref().map_or(0, LeanHead::resident_bytes)) as f64 / 1048576.0,
        rss_ready,
        status_mib("VmHWM:"),
        ms(layers, fw),
        ms(heads, decoded),
        ms(layers, fw) + ms(heads, decoded),
        mean,
        at(50),
        at(95),
        at(100),
        (disk_reads() - io0) as f64 / 1048576.0,
        load.as_secs_f64(),
        build.as_secs_f64(),
    );
    eprintln!(
        "forwards {fw}, decoded {decoded}, wall {:.1} s; tokens per pass with n-gram drafts: {:?}",
        wall.as_secs_f64(),
        drafts
            .iter()
            .map(|(k, (p, t))| (k.as_str(), *t as f64 / *p as f64))
            .collect::<Vec<_>>()
    );
    Ok(())
}
