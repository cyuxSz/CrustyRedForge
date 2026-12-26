#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter, Read, Write};

const K: usize = 4;

fn moe_topk_baseline(frame: &[u8]) -> [f32; K * 2] {
    let mut out = [0.0_f32; K * 2];
    if frame.len() < 4 {
        return out;
    }
    let (chunks, _) = frame[4..].as_chunks::<4>();
    let n = chunks.len().min(256);
    if n == 0 {
        return out;
    }
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(n);
    for (idx, &b) in chunks[..n].iter().enumerate() {
        let raw = f32::from_le_bytes(b);
        let v = if raw == 0.0 {
            0.0
        } else if raw.is_finite() {
            raw.clamp(-80.0, 80.0)
        } else {
            -80.0
        };
        pairs.push((idx, v));
    }
    // Descending by logit, deterministic tie-breaking by lowest expert index.
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let take = n.min(K);
    let max_v = pairs[0].1;
    let mut sum_exp = 0.0_f32;
    let mut exps = [0.0_f32; K];
    for i in 0..take {
        out[i] = pairs[i].0 as f32;
        let e = (pairs[i].1 - max_v).exp();
        exps[i] = e;
        sum_exp += e;
    }
    if sum_exp > 0.0 {
        for i in 0..take {
            out[K + i] = exps[i] / sum_exp;
        }
    }
    out
}

fn main() -> io::Result<()> {
    let mut reader = BufReader::with_capacity(65536, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(65536, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut payload = Vec::new();
    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        payload.resize(len, 0);
        reader.read_exact(&mut payload)?;
        let res = moe_topk_baseline(&payload);
        writer.write_all(&((K * 8) as u32).to_le_bytes())?;
        for v in res {
            writer.write_all(&v.to_le_bytes())?;
        }
    }
    writer.flush()
}
