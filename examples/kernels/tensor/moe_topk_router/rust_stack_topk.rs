#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter, Read, Write};

const K: usize = 4;

#[inline(always)]
fn moe_topk_stack(frame: &[u8]) -> [f32; K * 2] {
    let mut out = [0.0_f32; K * 2];
    if frame.len() < 4 {
        return out;
    }
    let (chunks, _) = frame[4..].as_chunks::<4>();
    let n = chunks.len().min(256);
    if n == 0 {
        return out;
    }

    // Zero-allocation O(N) stack Top-4 insertion network (no Vec alloc, no full O(N log N) sort).
    let mut top_v = [f32::NEG_INFINITY; K];
    let mut top_i = [u32::MAX; K];
    for (idx, &b) in chunks[..n].iter().enumerate() {
        let raw = f32::from_le_bytes(b);
        let v = if raw.is_finite() {
            raw.clamp(-80.0, 80.0)
        } else {
            -80.0
        };
        let uidx = idx as u32;
        if v > top_v[K - 1] || (v == top_v[K - 1] && uidx < top_i[K - 1]) {
            let mut pos = K - 1;
            while pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && uidx < top_i[pos - 1]))
            {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos -= 1;
            }
            top_v[pos] = v;
            top_i[pos] = uidx;
        }
    }

    let take = n.min(K);
    let max_v = top_v[0];
    let mut sum_exp = 0.0_f32;
    let mut exps = [0.0_f32; K];
    for i in 0..take {
        out[i] = top_i[i] as f32;
        let e = (top_v[i] - max_v).exp();
        exps[i] = e;
        sum_exp += e;
    }
    if sum_exp > 0.0 {
        let inv = 1.0_f32 / sum_exp;
        for i in 0..take {
            out[K + i] = exps[i] * inv;
        }
    }
    out
}

fn main() {
    let mut reader = BufReader::with_capacity(65536, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(65536, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut payload = Vec::new();
    let mut out_bytes = [0u8; 4 + K * 8];
    out_bytes[0..4].copy_from_slice(&((K * 8) as u32).to_le_bytes());
    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(_) => return,
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        payload.resize(len, 0);
        if reader.read_exact(&mut payload).is_err() {
            return;
        }
        let res = moe_topk_stack(&payload);
        for (i, v) in res.iter().enumerate() {
            out_bytes[4 + i * 4..8 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let _ = writer.write_all(&out_bytes);
    }
    let _ = writer.flush();
}
