//! `redforge-tensor`'s `lean_head` example with one more choice: `--kernel avx2`. It fails, instead
//! of falling back, when the CPU has no AVX2, so that a timing is never of another kernel.

#[path = "../../redforge-tensor/examples/lean_head.rs"]
mod base;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    base::run(&|name| match name {
        "avx2" => redforge_simd::CpuAvx2Backend::detect().map(|_| redforge_simd::fastest()),
        _ => None,
    })
}
