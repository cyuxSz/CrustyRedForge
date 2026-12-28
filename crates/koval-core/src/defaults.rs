#![forbid(unsafe_code)]

//! Values used when a caller gives none, shared by the command line and MCP.

pub const GENERATIONS: u32 = 3;
pub const BEAM_WIDTH: usize = 2;
pub const MAX_REPAIRS: u32 = 2;
pub const KEEP_GENERATIONS: u32 = 2;
pub const BENCH_RUNS: usize = 7;
pub const BENCH_SCALE: usize = 1;
pub const TIMEOUT_MS: u64 = 15_000;
pub const JS_ROUNDS: usize = 11;
pub const JS_TIMEOUT_MS: u64 = 60_000;
pub const PROGRAM_ROUNDS: usize = 11;
pub const PROGRAM_TIMEOUT_MS: u64 = 60_000;
pub const VALGRIND_TIMEOUT_MS: u64 = 600_000;
