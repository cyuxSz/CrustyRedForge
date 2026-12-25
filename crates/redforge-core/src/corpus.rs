#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Deterministic SplitMix64 PRNG (zero external RNG dependencies, reproducible across OS/arch).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % max_exclusive
    }
}

/// Selects optional adversarial corpus probes added alongside deterministic boundary, property, and fuzz frames.
/// - `Standard`: default boundary + property + fuzz corpus.
/// - `Security`: adds Unicode bidi/invisible/tag/C1 controls, ANSI escape attacks, and path/delimiter edge cases.
/// - `Stress`: adds all `Security` probes plus sparse huge-ID (`10_000_000`, `u64::MAX`) and large 32 KB streaming frames
///   designed to catch `O(max_id)` memory-bomb DoS and `O(N^2)` regressions.
/// - `Tensor`: adds deterministic adversarial floating-point & quantized tensor frames (`subnormals`,
///   `NaN/Inf guards`, `all-zeros`, `alternating -1/+1`, `max-block scales`, and non-aligned prime
///   vector lengths `37`, `257`, `4099`) for LLM / MoE / quantized dot-product kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CorpusProfile {
    #[default]
    Standard,
    Security,
    Stress,
    Tensor,
}

impl CorpusProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Security => "security",
            Self::Stress => "stress",
            Self::Tensor => "tensor",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusConfig {
    pub seed: u64,
    pub property_cases: usize,
    pub fuzz_cases: usize,
    pub max_payload_bytes: usize,
    pub custom_corpus_dir: Option<PathBuf>,
    #[serde(default)]
    pub profile: CorpusProfile,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        Self {
            seed: 0xC0DE_B100_D001,
            property_cases: 160,
            fuzz_cases: 320,
            max_payload_bytes: 4096,
            custom_corpus_dir: None,
            profile: CorpusProfile::Standard,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Corpus {
    pub seed: u64,
    pub frames: Vec<Vec<u8>>,
}

/// Encodes a deterministic `f32` tensor slice as `[u32_le len][f32_le * len]`.
pub fn encode_f32_tensor_frame(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + values.len() * 4);
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl Corpus {
    /// Generates boundary edge cases, structured property inputs, adversarial fuzz inputs,
    /// optional domain-specific seed files from `custom_corpus_dir`, and optional `CorpusProfile`
    /// security/stress/tensor probes.
    pub fn generate(cfg: &CorpusConfig) -> Self {
        let mut rng = SplitMix64::new(cfg.seed);
        let mut frames = Vec::with_capacity(32 + cfg.property_cases + cfg.fuzz_cases);

        if let Some(dir) = &cfg.custom_corpus_dir
            && let Ok(entries) = load_custom_frames(dir)
        {
            frames.extend(entries);
        }

        // 1. Mandatory boundary & adversarial edge cases
        frames.push(Vec::new()); // empty
        frames.push(vec![0u8]); // single zero
        frames.push(vec![0xFFu8]); // single max byte
        frames.push(vec![b'\n'; 64]); // newline flood
        frames.push(vec![b';'; 64]); // delimiter flood
        frames.push(vec![b' '; 128]); // whitespace flood
        frames.push(vec![0u8; 256]); // null block
        frames.push(vec![0xFFu8; 256]); // 0xFF block
        frames.push((0u8..=255u8).collect()); // full byte alphabet
        frames.push(b"key=val;dup=1;dup=2;empty=;trailing=;\n".to_vec());
        frames.push(b"overflow=18446744073709551615;overflow2=99999999999999999999999;\n".to_vec());
        frames.push(b"=no_key;valid=42;bad_digits=42a;zero=0;\n".to_vec());

        // 1b. Optional adversarial security & stress probes (Unicode/bidi/ANSI, paths, sparse huge IDs)
        if matches!(cfg.profile, CorpusProfile::Security | CorpusProfile::Stress) {
            // Unicode bidi overrides, zero-width, BOM, C1 CSI, Unicode Tags & Variation Selectors
            frames.push(
                "safe_\u{202E}rlo\u{200B}zwsp\u{FEFF}bom\u{00AD}shy\u{061C}alm\u{180E}mvs\u{009B}c1\u{FFF9}ia\u{FE0F}vs\u{E0001}tag\u{E0100}vs2_á_ñ_日本語_🦀\r\n"
                    .as_bytes()
                    .to_vec(),
            );
            // ANSI CSI / OSC / DCS / PM / APC + incomplete escape sequences
            frames.push(
                b"a\x1b[31;1mred\x1b[0m b\x1b]0;title\x07c\x1b]8;;https://ex\x1b\\d\x1bPdcs\x1b\\e\x1b^pm\x07f\x1b(Bg\x1b[12\x1b"
                    .to_vec(),
            );
            // Path traversal, native Unix colons/backslashes, NUL bytes, Markdown/entity triggers
            frames.push(
                b"../etc/passwd;slot\\1.dat;slot:1.sav;dir/\0file;   #hdr;1. item;a_b;_c_;&amp;|\r\n\r\n"
                    .to_vec(),
            );
            // Sparse extreme numeric IDs (catches O(max_id) allocation DoS)
            frames.push(
                b"id=0;id=1;id=10000000;id=4294967295;id=18446744073709551615;neg=-1;\n".to_vec(),
            );
        }

        if cfg.profile == CorpusProfile::Stress {
            // 32 KiB structured streaming frame (exposes O(N^2) / repeated-alloc bottlenecks)
            let mut large = Vec::with_capacity(32 * 1024);
            let pattern =
                b"sparse_id=10000000;k1=42;u=\xc3\xa1_\xc3\xa9;\x1b[32mok\x1b[0m;slot:1=99;\n";
            while large.len() + pattern.len() <= 32 * 1024 {
                large.extend_from_slice(pattern);
            }
            frames.push(large);
        }

        if cfg.profile == CorpusProfile::Tensor {
            // 1. All-zeros (non-aligned prime len = 37)
            frames.push(encode_f32_tensor_frame(&[0.0_f32; 37]));
            // 2. Alternating -1.0 / +1.0 (non-aligned prime len = 257; tests cancellation & SIMD tail)
            let alt: Vec<f32> = (0..257)
                .map(|i| if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 })
                .collect();
            frames.push(encode_f32_tensor_frame(&alt));
            // 3. Subnormals & signed zero edge cases (len = 37)
            let subnormals: Vec<f32> = (0..37)
                .map(|i| match i % 5 {
                    0 => f32::from_bits(1),       // smallest positive subnormal (~1.4e-45)
                    1 => -f32::from_bits(1),      // smallest negative subnormal
                    2 => f32::MIN_POSITIVE * 0.5, // largest subnormal boundary
                    3 => -0.0_f32,
                    _ => f32::MIN_POSITIVE,
                })
                .collect();
            frames.push(encode_f32_tensor_frame(&subnormals));
            // 4. NaN / +Inf / -Inf / extreme finite guards (len = 37)
            let special: Vec<f32> = (0..37)
                .map(|i| match i % 6 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => f32::MAX,
                    4 => f32::MIN,
                    _ => 0.0_f32,
                })
                .collect();
            frames.push(encode_f32_tensor_frame(&special));
            // 5. Max-block scales & quantization saturation on large prime vector (len = 4099)
            let max_scales: Vec<f32> = (0..4099)
                .map(|i| match i % 4 {
                    0 => 65504.0_f32,  // IEEE f16 max finite scale
                    1 => -65504.0_f32, // IEEE f16 min finite scale
                    2 => 127.0_f32,    // i8 max activation
                    _ => -128.0_f32,   // i8 min activation
                })
                .collect();
            frames.push(encode_f32_tensor_frame(&max_scales));
        }

        // 2. Structured property-based cases
        for i in 0..cfg.property_cases {
            let record_count = 1 + rng.next_usize(64);
            let mut buf = Vec::with_capacity(record_count * 24);
            for r in 0..record_count {
                let key_len = 1 + rng.next_usize(14);
                for _ in 0..key_len {
                    let ch = b'a' + (rng.next_usize(26) as u8);
                    buf.push(ch);
                }
                buf.push(b'=');
                let val = (rng.next_u64() % 1_000_000).wrapping_add((i as u64) * 13 + r as u64);
                push_u64_ascii(&mut buf, val);
                buf.push(if rng.next_usize(4) == 0 { b'\n' } else { b';' });
            }
            frames.push(buf);
        }

        // 3. Adversarial fuzzing cases (arbitrary binary + bit-flipped structured mutations)
        for idx in 0..cfg.fuzz_cases {
            if idx % 3 == 0 && !frames.is_empty() {
                let base_idx = rng.next_usize(frames.len());
                let mut mutated = frames[base_idx].clone();
                if !mutated.is_empty() {
                    let flips = 1 + rng.next_usize(8);
                    for _ in 0..flips {
                        let pos = rng.next_usize(mutated.len());
                        mutated[pos] ^= 1u8 << (rng.next_usize(8) as u8);
                    }
                }
                frames.push(mutated);
            } else {
                let len = 1 + rng.next_usize(cfg.max_payload_bytes.max(2));
                let mut buf = vec![0u8; len];
                let mut offset = 0;
                while offset < len {
                    let word = rng.next_u64().to_le_bytes();
                    let take = (len - offset).min(8);
                    buf[offset..offset + take].copy_from_slice(&word[..take]);
                    offset += take;
                }
                frames.push(buf);
            }
        }

        Self {
            seed: cfg.seed,
            frames,
        }
    }

    pub fn encode_wire(&self) -> Vec<u8> {
        encode_frames(&self.frames)
    }
}

#[inline(always)]
fn push_u64_ascii(buf: &mut Vec<u8>, mut val: u64) {
    if val == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut pos = 20;
    while val > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    buf.extend_from_slice(&tmp[pos..]);
}

fn load_custom_frames(dir: &Path) -> Result<Vec<Vec<u8>>, std::io::Error> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if let Ok(bytes) = fs::read(p) {
            out.push(bytes);
        }
    }
    Ok(out)
}

pub fn encode_frames(frames: &[Vec<u8>]) -> Vec<u8> {
    let total: usize = frames.iter().map(|f| 4 + f.len()).sum();
    let mut out = Vec::with_capacity(total);
    for frame in frames {
        let len = frame.len() as u32;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(frame);
    }
    out
}

/// Zero-copy framed binary decoder returning borrowed payload slices.
pub fn decode_frame_slices(mut raw: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut frames = Vec::new();
    while !raw.is_empty() {
        if raw.len() < 4 {
            return Err(format!("truncated frame header ({} bytes left)", raw.len()));
        }
        let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        raw = &raw[4..];
        if raw.len() < len {
            return Err(format!(
                "truncated frame body: expected {len} bytes, got {}",
                raw.len()
            ));
        }
        frames.push(&raw[..len]);
        raw = &raw[len..];
    }
    Ok(frames)
}

pub fn decode_frames(raw: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    Ok(decode_frame_slices(raw)?
        .into_iter()
        .map(|s| s.to_vec())
        .collect())
}

/// Delta-debugging style shrinker: reduces a failing payload to the minimal failing byte slice
/// using a single reusable scratch buffer (zero per-probe allocations).
pub fn shrink_failing_input<F>(mut failing: Vec<u8>, mut still_fails: F) -> Vec<u8>
where
    F: FnMut(&[u8]) -> bool,
{
    if failing.is_empty() {
        return failing;
    }
    if still_fails(&[]) {
        return Vec::new();
    }
    let mut candidate = Vec::with_capacity(failing.len());
    let mut chunk_size = (failing.len() / 2).max(1);
    while chunk_size >= 1 && failing.len() > 1 {
        let mut reduced = false;
        let mut i = 0;
        while i < failing.len() {
            let end = (i + chunk_size).min(failing.len());
            candidate.clear();
            candidate.extend_from_slice(&failing[..i]);
            candidate.extend_from_slice(&failing[end..]);
            if still_fails(&candidate) {
                failing.clear();
                failing.extend_from_slice(&candidate);
                reduced = true;
                break;
            }
            i += chunk_size;
        }
        if !reduced {
            if chunk_size == 1 {
                break;
            }
            chunk_size /= 2;
        }
    }
    failing
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_roundtrip() {
        let frames = vec![vec![], vec![1, 2, 3], b"hello=world\n".to_vec()];
        let wire = encode_frames(&frames);
        let decoded = decode_frames(&wire).expect("valid wire");
        assert_eq!(frames, decoded);
    }

    #[test]
    fn shrinker_finds_minimal_trigger() {
        let payload = b"aaaaaaa=BAD_TOKEN;bbbbbbbb".to_vec();
        let shrunk = shrink_failing_input(payload, |slice| slice.contains(&b'='));
        assert_eq!(shrunk, b"=");
    }

    #[test]
    fn corpus_profiles_add_adversarial_security_and_stress_probes() {
        let std_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Standard,
            ..Default::default()
        });
        let sec_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Security,
            ..Default::default()
        });
        let stress_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Stress,
            ..Default::default()
        });
        assert_eq!(sec_c.frames.len(), std_c.frames.len() + 4);
        assert_eq!(stress_c.frames.len(), sec_c.frames.len() + 1);
        assert!(
            stress_c.frames.iter().any(|f| f.len() >= 30_000),
            "Stress profile must include >=30KB streaming frame"
        );

        let tensor_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Tensor,
            ..Default::default()
        });
        assert_eq!(tensor_c.frames.len(), std_c.frames.len() + 5);
        // Verify prime vector lengths 37, 257, 4099 encoded as [u32_le len][f32_le * len]
        assert!(
            tensor_c.frames.iter().any(|f| f.len() == 4 + 37 * 4),
            "Tensor profile must include len=37 frame"
        );
        assert!(
            tensor_c.frames.iter().any(|f| f.len() == 4 + 257 * 4),
            "Tensor profile must include len=257 frame"
        );
        assert!(
            tensor_c.frames.iter().any(|f| f.len() == 4 + 4099 * 4),
            "Tensor profile must include len=4099 frame"
        );
    }
}
