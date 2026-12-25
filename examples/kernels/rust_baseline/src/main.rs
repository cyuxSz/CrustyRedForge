#![forbid(unsafe_code)]
use std::io::{self, Read, Write};

// Deliberate "Rust v1" baseline: allocates Vecs/Strings per frame, clones defensively,
// and uses unbuffered stdin/stdout to demonstrate measurable gains under Gate 1 + Gate 2.
fn process_frame_v1(frame: &[u8]) -> Vec<u8> {
    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;

    let mut records: Vec<Vec<u8>> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    for &b in frame {
        if b == b';' || b == b'\n' {
            records.push(current.clone());
            current.clear();
        } else {
            current.push(b);
        }
    }
    if !current.is_empty() {
        records.push(current);
    }

    for rec in records {
        if rec.is_empty() {
            continue;
        }
        if let Some(pos) = rec.iter().position(|&b| b == b'=') {
            let key = rec[..pos].to_vec();
            let val = rec[pos + 1..].to_vec();
            if !key.is_empty() {
                count += 1;
                for b in key.clone() {
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
                if !val.is_empty() && val.iter().all(|b| b.is_ascii_digit()) {
                    let s = String::from_utf8(val).unwrap_or_default();
                    if let Ok(v) = s.parse::<u64>() {
                        sum = sum.wrapping_add(v);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&hash.to_le_bytes());
    out
}

fn main() -> io::Result<()> {
    let mut stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut len_buf = [0u8; 4];

    loop {
        match stdin.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        let mut frame = vec![0u8; len];
        stdin.read_exact(&mut frame)?;
        let out = process_frame_v1(&frame);
        stdout.write_all(&(out.len() as u32).to_le_bytes())?;
        stdout.write_all(&out)?;
    }
    stdout.flush()
}
