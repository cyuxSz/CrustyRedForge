#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter, Read, Write};

fn ternary_i2s_dot(frame: &[u8]) -> i32 {
    let n_quads = frame.len() / 5;
    if n_quads == 0 {
        return 0;
    }
    let packed = &frame[..n_quads];
    let acts = &frame[n_quads..n_quads * 5];
    let mut acc: i32 = 0;
    for q in 0..n_quads {
        let byte = packed[q];
        let base = q * 4;
        for lane in 0..4 {
            let code = (byte >> (lane * 2)) & 0b11;
            let w: i32 = match code {
                0 => -1,
                2 => 1,
                _ => 0,
            };
            let a = (acts[base + lane] as i8) as i32;
            acc = acc.wrapping_add(w.wrapping_mul(a));
        }
    }
    acc
}

fn main() {
    let mut reader = BufReader::with_capacity(65536, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(65536, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut payload = Vec::new();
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
        let dot = ternary_i2s_dot(&payload);
        let _ = writer.write_all(&4u32.to_le_bytes());
        let _ = writer.write_all(&dot.to_le_bytes());
    }
    let _ = writer.flush();
}
