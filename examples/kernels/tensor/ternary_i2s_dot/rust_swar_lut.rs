#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter, Read, Write};

const fn build_i2s_lut() -> [[i8; 4]; 256] {
    let mut lut = [[0i8; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut lane = 0usize;
        while lane < 4 {
            let code = (b >> (lane * 2)) & 3;
            lut[b][lane] = if code == 0 {
                -1
            } else if code == 2 {
                1
            } else {
                0
            };
            lane += 1;
        }
        b += 1;
    }
    lut
}

// 1 KiB L1-cache-resident 4-weight parallel decoder LUT (zero branches in hot loop).
const I2S_LUT: [[i8; 4]; 256] = build_i2s_lut();

#[inline(always)]
fn ternary_i2s_dot(frame: &[u8]) -> i32 {
    let n_quads = frame.len() / 5;
    if n_quads == 0 {
        return 0;
    }
    let packed = &frame[..n_quads];
    let acts = &frame[n_quads..n_quads * 5];
    let (act_quads, _) = acts.as_chunks::<4>();

    let mut a0: i32 = 0;
    let mut a1: i32 = 0;
    let mut a2: i32 = 0;
    let mut a3: i32 = 0;

    for (&p, x) in packed.iter().zip(act_quads.iter()) {
        let w = I2S_LUT[p as usize];
        a0 = a0.wrapping_add(i32::from(w[0]) * i32::from(x[0] as i8));
        a1 = a1.wrapping_add(i32::from(w[1]) * i32::from(x[1] as i8));
        a2 = a2.wrapping_add(i32::from(w[2]) * i32::from(x[2] as i8));
        a3 = a3.wrapping_add(i32::from(w[3]) * i32::from(x[3] as i8));
    }
    a0.wrapping_add(a1).wrapping_add(a2.wrapping_add(a3))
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
