//! The AVX2 kernels against the one-row kernels, bit for bit.

use redforge_simd::{CpuAvx2Backend, fastest};
use redforge_tensor::{ComputeBackend, CpuSwarBackend, Q4Block, Q8Block};

#[test]
fn groups_of_rows_equal_the_one_row_kernels_bit_for_bit() {
    let Some(avx2) = CpuAvx2Backend::detect() else {
        println!("no AVX2 here: nothing to compare");
        return;
    };
    let mut s = 0x0DDB_1A5E_5BAD_5EEDu64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // Row counts around the group size, one and several inputs, short and long rows.
    for (rows, bpr, n) in [
        (1usize, 1usize, 1usize),
        (7, 2, 1),
        (8, 28, 3),
        (9, 28, 1),
        (17, 5, 4),
        (40, 152, 2),
        (16, 28, 9),
    ] {
        for case in 0..5 {
            // 0 and 1: extreme digits; 3: any f16, infinities and NaN included; 4: tiny scales.
            let mut scale = |base: u16| match case {
                3 => next() as u16,
                4 => next() as u16 & 0x83FF,
                _ => base | (next() as u16 & 0x83FF),
            };
            let d4: Vec<u16> = (0..rows * bpr).map(|_| scale(0x2C00)).collect();
            let dx: Vec<u16> = (0..n * bpr).map(|_| scale(0x3000) & 0x7FFF).collect();
            let q4: Vec<Q4Block> = d4
                .iter()
                .map(|d| Q4Block {
                    d_bits: *d,
                    qs: std::array::from_fn(|_| match case {
                        0 => 0xFF,
                        1 => 0x00,
                        _ => next() as u8,
                    }),
                })
                .collect();
            let x: Vec<Q8Block> = dx
                .iter()
                .map(|d| Q8Block {
                    d_bits: *d,
                    qs: std::array::from_fn(|_| match case {
                        0 | 1 => -128,
                        _ => next() as i8,
                    }),
                })
                .collect();
            let raw: Vec<u8> = d4
                .iter()
                .flat_map(|d| {
                    let d = d.to_le_bytes();
                    let q: [u8; 32] = std::array::from_fn(|_| match case {
                        0 => 0x80,
                        1 => 0x7F,
                        _ => next() as u8,
                    });
                    d.into_iter().chain(q)
                })
                .collect();
            let (mut a, mut b) = (vec![1f32; rows * n], vec![2f32; rows * n]);
            let check = |what: &str, a: &[f32], b: &[f32]| {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    // Two NaN count as equal: their payload has no meaning.
                    assert!(
                        x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                        "{what} rows={rows} bpr={bpr} n={n} case={case} at {i}: {x} vs {y}"
                    );
                }
            };
            CpuSwarBackend.q4_0_rows(&q4, &x, n, &mut a);
            avx2.q4_0_rows(&q4, &x, n, &mut b);
            check("q4_0", &a, &b);
            let mut packed = q4.clone();
            redforge_tensor::packed::pack(&mut packed, bpr);
            let reset = |out: &mut [f32]| {
                for (dst, &expected) in out.iter_mut().zip(&a) {
                    *dst = if expected == 0.0 { 1.0 } else { 0.0 };
                }
            };
            reset(&mut b);
            avx2.q4_0_packed_rows(&packed, &x, n, &mut b);
            check("packed q4_0", &a, &b);
            reset(&mut b);
            CpuSwarBackend.q4_0_packed_rows(&packed, &x, n, &mut b);
            check("packed q4_0 by the default", &a, &b);
            CpuSwarBackend.q8_0_rows(&raw, &x, n, &mut a);
            avx2.q8_0_rows(&raw, &x, n, &mut b);
            check("q8_0", &a, &b);
        }
    }
}

#[test]
fn empty_shapes_do_nothing_or_zero() {
    let k = fastest();
    k.q4_0_rows(&[], &[], 1, &mut []);
    let mut out = [5.0f32; 9];
    k.q8_0_rows(&[], &[], 1, &mut out);
    assert_eq!(out, [0.0; 9]);
}

#[test]
fn the_choice_follows_the_cpu() {
    let name = if CpuAvx2Backend::detect().is_some() {
        "cpu-avx2"
    } else {
        "cpu-rows8"
    };
    assert_eq!(fastest().name(), name);
}
