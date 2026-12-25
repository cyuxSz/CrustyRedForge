#![forbid(unsafe_code)]
use std::collections::HashMap;
use std::io::{self, Read, Write};

// Modeled on generic 3D mesh processing hot path: quantizes raw f32 vertex triplets into welded unique vertices + index count.
fn process_mesh_frame(frame: &[u8]) -> Vec<u8> {
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut next_id: u32 = 0;

    for chunk in frame.chunks_exact(12) {
        let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            continue;
        }
        let key = (
            (x.clamp(-1e5, 1e5) * 1000.0).round() as i32,
            (y.clamp(-1e5, 1e5) * 1000.0).round() as i32,
            (z.clamp(-1e5, 1e5) * 1000.0).round() as i32,
        );
        let id = *map.entry(key).or_insert_with(|| {
            let cur = next_id;
            next_id += 1;
            cur
        });
        indices.push(id);
    }

    let mut checksum: u64 = 0xCBF2_9CE4_8422_2325;
    for idx in &indices {
        checksum ^= *idx as u64;
        checksum = checksum.wrapping_mul(0x0000_0100_0000_01B3);
    }

    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&(next_id as u64).to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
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
        let out = process_mesh_frame(&frame);
        stdout.write_all(&(out.len() as u32).to_le_bytes())?;
        stdout.write_all(&out)?;
    }
    stdout.flush()
}
