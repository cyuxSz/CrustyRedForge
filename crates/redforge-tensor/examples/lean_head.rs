//! Greedy decoding of `tools/lean_head/prompts.tsv` with the LM head in RAM or left on disk.
//!
//! `lean_head MODEL PROMPTS [--head ram|lean|stream] [--kernel swar|rows8] [--dirs FILE] [--k N]
//!  [--embd ram|disk] [--layers ram|disk] [--draft N] [--min-ngram N] [--kind NAME] [--threads N] [--spin MICROS] [--pack yes|no] [--save-dirs FILE] [--tokens OUT] [--every N]`
//!
//! One process per configuration, so the RSS figures belong to it alone. `--save-dirs` computes
//! the directions from a built-in text and exits; the file only changes speed, never the tokens.

use redforge_tensor::gguf::{GgufFile, GgufLimits};
use redforge_tensor::qwen2::lean_head::{FileRows, LeanHead, directions, states};
use redforge_tensor::qwen2::{Path, Qwen2Model, Streaming, Tokenizer, argmax, with_pool_spin};
use redforge_tensor::rows8::CpuRows8Backend;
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

/// What followed the last earlier copy of the text's longest suffix (3 tokens down to `min_n`).
fn draft(ids: &[usize], min_n: usize, max: usize) -> &[usize] {
    let p = ids.len();
    if max == 0 {
        return &[];
    }
    for n in (min_n.max(1)..=3usize.min(p - 1)).rev() {
        let key = &ids[p - n..];
        if let Some(at) = (0..p - n).rev().find(|a| ids[*a..a + n] == *key) {
            return &ids[at + n..(at + n + max).min(p)];
        }
    }
    &[]
}

#[allow(dead_code)] // unused when another crate's example includes this file
fn main() -> Res<()> {
    run(&|_| None)
}

/// The example, with `extra` as the source of the kernels that this crate does not have.
pub fn run(extra: &dyn Fn(&str) -> Option<&'static dyn ComputeBackend>) -> Res<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("missing MODEL")?;
    let prompts = args.next().ok_or("missing PROMPTS")?;
    let mut opt: BTreeMap<String, String> = BTreeMap::new();
    while let Some(k) = args.next() {
        let v = args.next().ok_or_else(|| format!("{k} needs a value"))?;
        opt.insert(k, v);
    }
    let get = |k: &str, d: &str| opt.get(k).cloned().unwrap_or_else(|| d.to_string());
    let head_mode = get("--head", "ram");
    let lean = head_mode == "lean";
    let layers_disk = get("--layers", "ram") == "disk";
    let k: usize = get("--k", "8").parse()?;
    let threads: usize = get("--threads", "0").parse()?;
    let spin = Duration::from_micros(get("--spin", "50").parse()?);
    let embd_disk = get("--embd", "ram") == "disk";
    let max_draft: usize = get("--draft", "0").parse()?;
    let min_n: usize = get("--min-ngram", "2").parse()?;
    let only = get("--kind", "");
    let every: usize = get("--every", "1").parse::<usize>()?.max(1);
    let backend: &'static dyn ComputeBackend = match get("--kernel", "swar").as_str() {
        "rows8" => &CpuRows8Backend,
        "swar" => &CpuSwarBackend,
        other => extra(other).ok_or_else(|| format!("no kernel {other} here"))?,
    };
    let path = Path::Optimized(backend);

    let t0 = Instant::now();
    let lim = GgufLimits::default();
    let mut r = std::io::BufReader::new(std::fs::File::open(&model)?);
    let g = GgufFile::read_header(&mut r, &lim)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let embd_disk = embd_disk || (lean && g.tensor("output.weight").is_none());
    let mut m = Qwen2Model::load_streaming(
        &g,
        std::fs::File::open(&model)?,
        &lim,
        Streaming {
            embedding: embd_disk,
            layers: layers_disk,
            head: head_mode != "ram",
        },
    )?;
    if get("--pack", "no") == "yes" {
        m.pack();
    }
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
        let head = LeanHead::build(src, rows, cols, m.embedding(), dirs)?;
        // The SWAR runs keep the head's own kernel, as in the earlier measurements.
        Some(match backend.name() {
            "cpu-avx2" => head.with_kernel(backend),
            _ => head,
        })
    } else {
        None
    };
    let build = t0.elapsed();
    let rss_ready = status_mib("RssAnon:");

    let text = std::fs::read_to_string(&prompts)?;
    let (mut layers, mut heads, mut prefill) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let (mut decoded, mut full, mut passes, mut drafted, mut prompt_toks) = (0, 0, 0, 0, 0);
    // Everything after the first token of each prompt, wall time: what a reader of the text sees.
    let (mut after_first, mut later) = (Duration::ZERO, 0usize);
    let mut reads: Vec<usize> = Vec::new();
    let mut dump = String::new();
    let io0 = disk_reads();
    let wall = Instant::now();
    with_pool_spin(threads, spin, |pool| -> Res<()> {
        let mut pick = |h: &[f32]| -> Res<usize> {
            let t = Instant::now();
            let id = match &head {
                None => argmax(&m.head_logits(h, path, Some(pool))?),
                Some(l) => {
                    let (id, s) = l.greedy(h)?;
                    reads.push(s.rows_read);
                    full += usize::from(s.full_scan);
                    id
                }
            };
            heads += t.elapsed();
            Ok(id)
        };
        for line in text.lines().step_by(every) {
            let mut f = line.splitn(3, '\t');
            let (kind, n) = (f.next().unwrap_or(""), f.next().unwrap_or("0"));
            if !only.is_empty() && !only.split(',').any(|o| o == kind) {
                continue;
            }
            let n: usize = n.parse()?;
            let raw = f.next().ok_or("bad prompt line")?;
            let prompt = raw.replace("\\n", "\n").replace("\\\\", "\\");
            let mut ids = tok.encode(&prompt)?;
            let end = ids.len().checked_add(n).ok_or("token count overflow")?;
            prompt_toks += ids.len();
            let mut cache = m.new_cache(end)?;
            let t = Instant::now();
            let hs = m.hidden_batch(&ids, &mut cache, path, Some(pool))?;
            prefill += t.elapsed();
            if n > 0 {
                ids.push(pick(&hs[hs.len() - m.cfg.dim..])?);
                decoded += 1;
            }
            let (t_after, had) = (Instant::now(), ids.len());
            while ids.len() < end {
                let d = draft(&ids, min_n, max_draft.min(end - ids.len() - 1)).to_vec();
                let mut batch = vec![ids[ids.len() - 1]];
                batch.extend(&d);
                let t = Instant::now();
                let hs = m.hidden_batch(&batch, &mut cache, path, Some(pool))?;
                layers += t.elapsed();
                passes += 1;
                drafted += d.len();
                for (i, h) in hs.chunks(m.cfg.dim).enumerate() {
                    let id = pick(h)?;
                    ids.push(id);
                    decoded += 1;
                    // The next state is only valid if the draft guessed this token.
                    if d.get(i) != Some(&id) {
                        break;
                    }
                }
                // The newest token has no K and V yet; rejected positions are overwritten.
                cache.len = ids.len() - 1;
            }
            after_first += t_after.elapsed();
            later += ids.len() - had;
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
        "| {}{}{} | {}{} | {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.2} | **{:.1}** | {:.2} | {:.0} / {} / {} / {} | {full} | {:.1} | {:.2} / {:.2} | {:.1} |",
        match head_mode.as_str() {
            "ram" => "head in RAM".to_string(),
            "lean" => format!("head on disk, k={k}"),
            _ => "head streamed whole".to_string(),
        },
        if embd_disk { ", embedding on disk" } else { "" },
        if layers_disk { ", layers on disk" } else { "" },
        backend.name(),
        if get("--pack", "no") == "yes" {
            " packed"
        } else {
            ""
        },
        max_draft,
        (m.resident_bytes() + head.as_ref().map_or(0, LeanHead::resident_bytes)) as f64 / 1048576.0,
        rss_ready,
        status_mib("VmHWM:"),
        ms(prefill, prompt_toks),
        ms(layers, decoded),
        ms(heads, decoded),
        ms(layers + heads, decoded),
        later as f64 / after_first.as_secs_f64().max(1e-9),
        decoded as f64 / passes.max(1) as f64,
        mean,
        at(50),
        at(95),
        at(100),
        (disk_reads() - io0) as f64 / 1048576.0,
        load.as_secs_f64(),
        build.as_secs_f64(),
        // Prompt and new tokens over the whole time, as tools/llama_ref counts them.
        (prompt_toks + decoded) as f64 / wall.as_secs_f64().max(1e-9),
    );
    eprintln!(
        "decoded {decoded}, passes {passes}, drafted {drafted}, wall {:.1} s",
        wall.as_secs_f64()
    );
    Ok(())
}
