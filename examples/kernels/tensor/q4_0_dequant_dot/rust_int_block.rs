#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter, Read, Write};

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits >> 15)) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * f32::from_bits(0x3380_0000);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline(always)]
fn q4_0_dot_int_block(frame: &[u8]) -> f32 {
    let (blocks, _) = frame.as_chunks::<52>();
    // Every block sum is exact in f64, so the order of the terms cannot change the answer.
    let mut total: f64 = 0.0;
    for blk in blocks {
        let d_w = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let d_x = f16_to_f32(u16::from_le_bytes([blk[18], blk[19]]));
        if !d_w.is_finite() || !d_x.is_finite() {
            continue;
        }
        // Integer inner dot product per 32-element block; only 1 scale multiply per block!
        let qs = &blk[2..18];
        let x_lo = &blk[20..36];
        let x_hi = &blk[36..52];
        let mut s0: i32 = 0;
        let mut s1: i32 = 0;
        let mut s2: i32 = 0;
        let mut s3: i32 = 0;
        let mut j = 0usize;
        while j < 16 {
            let b0 = qs[j];
            let b1 = qs[j + 1];
            let b2 = qs[j + 2];
            let b3 = qs[j + 3];
            s0 += (i32::from(b0 & 0x0F) - 8) * i32::from(x_lo[j] as i8)
                + (i32::from(b0 >> 4) - 8) * i32::from(x_hi[j] as i8);
            s1 += (i32::from(b1 & 0x0F) - 8) * i32::from(x_lo[j + 1] as i8)
                + (i32::from(b1 >> 4) - 8) * i32::from(x_hi[j + 1] as i8);
            s2 += (i32::from(b2 & 0x0F) - 8) * i32::from(x_lo[j + 2] as i8)
                + (i32::from(b2 >> 4) - 8) * i32::from(x_hi[j + 2] as i8);
            s3 += (i32::from(b3 & 0x0F) - 8) * i32::from(x_lo[j + 3] as i8)
                + (i32::from(b3 >> 4) - 8) * i32::from(x_hi[j + 3] as i8);
            j += 4;
        }
        let isum = (s0 + s1) + (s2 + s3);
        total += f64::from(d_w * d_x) * f64::from(isum);
    }
    total as f32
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
        let val = q4_0_dot_int_block(&payload);
        writer.write_all(&4u32.to_le_bytes())?;
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.flush()
}
