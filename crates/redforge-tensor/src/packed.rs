//! `Q4_0` rows stored eight at a time, in the order in which a wide kernel reads them.
//!
//! The idea of interleaving eight rows is llama.cpp's (`block_q4_0x8`, MIT); this layout is a
//! different one. A cell has the eight blocks of the same columns: first the eight scales, then
//! the bytes of the eight rows in turns of [`TURN`]. So one 32-byte load has four bytes of every
//! row, already in the lane of its row, and the memory of a group is read from start to end.
//!
//! Packing moves bytes inside the same `Vec`, so the weights take the same RAM as before. The
//! rows after the last whole group stay as they were.

use crate::Q4Block;

/// Rows of a group, and blocks of a cell.
pub const ROWS: usize = 8;
/// Consecutive bytes of one row.
pub const TURN: usize = 4;
/// Bytes of a cell: as many as eight blocks.
pub const CELL_BYTES: usize = ROWS * 18;

fn put(cell: &mut [Q4Block], at: usize, v: u8) {
    let b = &mut cell[at / 18];
    match at % 18 {
        0 => b.d_bits = b.d_bits & 0xFF00 | u16::from(v),
        1 => b.d_bits = b.d_bits & 0x00FF | u16::from(v) << 8,
        i => b.qs[i - 2] = v,
    }
}

fn get(cell: &[Q4Block], at: usize) -> u8 {
    let b = &cell[at / 18];
    match at % 18 {
        0 => b.d_bits as u8,
        1 => (b.d_bits >> 8) as u8,
        i => b.qs[i - 2],
    }
}

/// Where byte `i` of the values of row `r` is inside a cell.
fn place(r: usize, i: usize) -> usize {
    2 * ROWS + i / TURN * TURN * ROWS + r * TURN + i % TURN
}

/// Packs every whole group of eight rows of `bpr` blocks, in place.
pub fn pack(blocks: &mut [Q4Block], bpr: usize) {
    if bpr == 0 {
        return;
    }
    let mut old = Vec::with_capacity(ROWS * bpr);
    for group in blocks.chunks_exact_mut(ROWS * bpr) {
        old.clear();
        old.extend_from_slice(group);
        for (b, cell) in group.as_chunks_mut::<ROWS>().0.iter_mut().enumerate() {
            for r in 0..ROWS {
                let q = old[r * bpr + b];
                put(cell, 2 * r, q.d_bits as u8);
                put(cell, 2 * r + 1, (q.d_bits >> 8) as u8);
                for (i, v) in q.qs.iter().enumerate() {
                    put(cell, place(r, i), *v);
                }
            }
        }
    }
}

/// Block `b` of row `r` of a matrix of `blocks.len() / bpr` rows that went through [`pack`].
pub fn block(blocks: &[Q4Block], bpr: usize, r: usize, b: usize) -> Q4Block {
    let g = r / ROWS * ROWS * bpr;
    if g + ROWS * bpr > blocks.len() {
        return blocks[r * bpr + b];
    }
    let cell = &blocks[g + b * ROWS..][..ROWS];
    let r = r % ROWS;
    Q4Block {
        d_bits: u16::from_le_bytes([get(cell, 2 * r), get(cell, 2 * r + 1)]),
        qs: std::array::from_fn(|i| get(cell, place(r, i))),
    }
}

/// Rows `start..start + rows`, as they were before [`pack`].
pub fn unpacked(blocks: &[Q4Block], bpr: usize, start: usize, rows: usize) -> Vec<Q4Block> {
    (start..start + rows)
        .flat_map(|r| (0..bpr).map(move |b| block(blocks, bpr, r, b)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_moves_every_byte_and_can_be_undone() {
        for (rows, bpr) in [(1, 3), (8, 1), (8, 28), (17, 5), (40, 2)] {
            let mut n = 0u32;
            let mut next = || {
                n = n.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (n >> 24) as u8
            };
            let plain: Vec<Q4Block> = (0..rows * bpr)
                .map(|_| Q4Block {
                    d_bits: u16::from_le_bytes([next(), next()]),
                    qs: std::array::from_fn(|_| next()),
                })
                .collect();
            let mut p = plain.clone();
            pack(&mut p, bpr);
            assert_eq!(unpacked(&p, bpr, 0, rows), plain, "{rows}x{bpr}");
            if rows >= ROWS && bpr > 1 {
                assert_ne!(p, plain);
            }
            // The second cell byte group is the first four value bytes of rows 0 and 1.
            if rows >= ROWS {
                assert_eq!(get(&p[..ROWS], 2 * ROWS + TURN), plain[bpr].qs[0]);
            }
        }
    }
}
