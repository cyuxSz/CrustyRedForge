#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CorpusProfile {
    #[default]
    Standard,
    Security,
    Stress,
}

impl CorpusProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Security => "security",
            Self::Stress => "stress",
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
    pub custom_count: usize,
    boundary_start: usize,
    property_start: usize,
    excluded: HashSet<[u8; 32]>,
    fuzz_start: usize,
    /// User examples in a duel that the search never saw.
    pub(crate) held_out: usize,
}

/// Fewer user examples than this are used on both sides.
const MIN_EXAMPLES_TO_SPLIT: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Examples {
    All,
    Search,
    Duel,
}

impl Corpus {
    pub fn from_frames(seed: u64, frames: Vec<Vec<u8>>) -> Self {
        let count = frames.len();
        Self {
            seed,
            frames,
            custom_count: count,
            boundary_start: count,
            property_start: count,
            excluded: HashSet::new(),
            fuzz_start: count,
            held_out: 0,
        }
    }

    /// Generates boundary edge cases, structured property inputs, adversarial fuzz inputs,
    /// optional domain-specific seed files from `custom_corpus_dir`, and optional `CorpusProfile`
    /// security/stress probes.
    pub fn generate(cfg: &CorpusConfig) -> Result<Self, String> {
        Self::generate_with(cfg, Examples::All).inspect(|corpus| corpus.announce(cfg))
    }

    /// Like [`Self::generate`], without the user examples a duel keeps for itself: one of every
    /// four when there are enough. Whatever wins here must still pass a duel.
    pub fn for_search(cfg: &CorpusConfig) -> Result<Self, String> {
        Self::generate_with(cfg, Examples::Search).inspect(|corpus| corpus.announce(cfg))
    }

    /// Said once per command: the duels that follow read the same folder without repeating it.
    fn announce(&self, cfg: &CorpusConfig) {
        if let Some(dir) = &cfg.custom_corpus_dir {
            eprintln!(
                "Using {} of your examples from {}",
                self.custom_count,
                dir.display()
            );
        }
    }

    fn generate_with(cfg: &CorpusConfig, examples: Examples) -> Result<Self, String> {
        let mut rng = SplitMix64::new(cfg.seed);
        let mut frames = if let Some(dir) = &cfg.custom_corpus_dir {
            load_custom_frames(dir)?
        } else {
            Vec::new()
        };
        let mut seen = HashSet::new();
        // The examples set aside stay in `seen`, so nothing generated repeats them.
        frames.retain(|f| seen.insert(frame_key(f)));
        let split = examples != Examples::All && frames.len() >= MIN_EXAMPLES_TO_SPLIT;
        if split {
            let mut index = 0;
            frames.retain(|_| {
                index += 1;
                (index % 4 == 0) == (examples == Examples::Duel)
            });
        }
        let custom_count = frames.len();

        // 1. Optional adversarial security & stress probes (Unicode/bidi/ANSI, paths, sparse huge IDs)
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

        // Charge extra boundaries to the existing budget, taking fuzz slots first.
        let total = frames
            .len()
            .checked_add(12)
            .and_then(|n| n.checked_add(cfg.property_cases))
            .and_then(|n| n.checked_add(cfg.fuzz_cases))
            .ok_or("corpus frame count overflow")?;
        let probes = frames.split_off(custom_count);
        frames.extend(probes.into_iter().filter(|f| seen.insert(frame_key(f))));
        let boundary_start = frames.len();
        frames.extend(
            boundaries()
                .into_iter()
                .filter(|f| seen.insert(frame_key(f)))
                .take(total - boundary_start),
        );

        // 2. Structured property-based cases
        let property_start = frames.len();
        let property_end = property_start.saturating_add(cfg.property_cases).min(total);
        while frames.len() < property_end {
            let i = frames.len() - property_start;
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
            if seen.insert(frame_key(&buf)) {
                frames.push(buf);
            }
        }

        // 3. Keep mutations independent of probes the baseline may reject.
        let fuzz_start = frames.len();
        let mut collisions = 0;
        while frames.len() < total {
            let idx = frames.len() - fuzz_start;
            let frame = if idx.is_multiple_of(3) && fuzz_start > property_start {
                let base_idx = property_start + rng.next_usize(fuzz_start - property_start);
                let mut mutated = frames[base_idx].clone();
                if !mutated.is_empty() {
                    let flips = 1 + rng.next_usize(8);
                    for _ in 0..flips {
                        let pos = rng.next_usize(mutated.len());
                        mutated[pos] ^= 1u8 << (rng.next_usize(8) as u8);
                    }
                }
                mutated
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
                buf
            };
            if seen.insert(frame_key(&frame)) {
                frames.push(frame);
                collisions = 0;
            } else {
                collisions += 1;
                if collisions == 256 {
                    return Err(
                        "cannot generate enough distinct fuzz inputs within the size limit".into(),
                    );
                }
            }
        }

        Ok(Self {
            seed: cfg.seed,
            frames,
            custom_count,
            boundary_start,
            excluded: HashSet::new(),
            property_start,
            fuzz_start,
            held_out: if split && examples == Examples::Duel {
                custom_count
            } else {
                0
            },
        })
    }

    pub(crate) fn has_boundaries(&self) -> bool {
        self.boundary_start < self.property_start
    }

    pub(crate) fn without_boundaries(&self) -> Option<Self> {
        if self.boundary_start == self.property_start {
            return None;
        }
        let mut corpus = self.clone();
        let mut seen: HashSet<_> = self.frames.iter().map(|f| frame_key(f)).collect();
        seen.extend(&self.excluded);
        let mut rng = SplitMix64::new(self.seed);
        for frame in &mut corpus.frames[self.boundary_start..self.property_start] {
            loop {
                let replacement = format!("value={}\n", rng.next_u64()).into_bytes();
                if seen.insert(frame_key(&replacement)) {
                    *frame = replacement;
                    break;
                }
            }
        }
        Some(corpus)
    }

    /// Inputs the search did not see, not even when it repeated its own `search_scale` times.
    pub(crate) fn for_duel(
        cfg: &CorpusConfig,
        seed: u64,
        search_scale: usize,
    ) -> Result<Self, String> {
        let search = Self::generate_with(cfg, Examples::Search)?;
        let mut duel = Self::generate_with(
            &CorpusConfig {
                seed,
                ..cfg.clone()
            },
            Examples::Duel,
        )?;
        duel.excluded
            .extend(search.each_scaled(search_scale, |_| {}));
        if let Some(fallback) = search.without_boundaries() {
            duel.excluded
                .extend(fallback.each_scaled(search_scale, |_| {}));
        }
        let mut seen = duel.excluded.clone();
        let mut rng = SplitMix64::new(seed);
        for frame in &mut duel.frames {
            make_unique(frame, &mut seen, &mut rng);
        }
        Ok(duel)
    }

    /// Reuse the length distribution even when a single custom example dominates the corpus.
    pub(crate) fn scaled_wire(&self, scale: usize) -> Vec<u8> {
        if scale <= 1 {
            return self.encode_wire();
        }
        let base_bytes: usize = self.frames.iter().map(|f| 4 + f.len()).sum();
        let mut wire = Vec::with_capacity(base_bytes);
        self.each_scaled(scale, |frame| {
            wire.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            wire.extend_from_slice(frame);
        });
        wire
    }

    /// Calls `each` with every input of a run `scale` times larger. Returns the keys of them all,
    /// with those that were already excluded.
    fn each_scaled(&self, scale: usize, mut each: impl FnMut(&[u8])) -> HashSet<[u8; 32]> {
        let mut seeds = SplitMix64::new(self.seed);
        let mut seen = self.excluded.clone();
        let mut frame = Vec::new();
        for round in 0..scale.max(1) {
            let mut rng = SplitMix64::new(seeds.next_u64());
            for (index, template) in self.frames.iter().enumerate() {
                frame.clear();
                frame.extend_from_slice(template);
                if round > 0 {
                    if (self.property_start..self.fuzz_start).contains(&index) {
                        for byte in &mut frame {
                            randomize_symbol(byte, &mut rng);
                        }
                    } else if index >= self.fuzz_start
                        && !(index - self.fuzz_start).is_multiple_of(3)
                    {
                        for chunk in frame.chunks_mut(8) {
                            chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
                        }
                    } else {
                        mutate_example(&mut frame, &mut rng);
                    }
                }
                make_unique(&mut frame, &mut seen, &mut rng);
                each(&frame);
            }
        }
        seen
    }

    pub fn encode_wire(&self) -> Vec<u8> {
        encode_frames(&self.frames)
    }
}

fn frame_key(frame: &[u8]) -> [u8; 32] {
    Sha256::digest(frame).into()
}

fn make_unique(frame: &mut Vec<u8>, seen: &mut HashSet<[u8; 32]>, rng: &mut SplitMix64) {
    let mut retries = 0;
    while !seen.insert(frame_key(frame)) {
        if retries < 8 {
            mutate_example(frame, rng);
        } else if frame.len() <= 16 {
            // A short template can exhaust all same-length mutations.
            frame.push(rng.next_u64() as u8);
        } else {
            let pos = rng.next_usize(frame.len());
            frame[pos] ^= 1 << rng.next_usize(8);
        }
        retries += 1;
    }
}

fn boundaries() -> Vec<Vec<u8>> {
    let numbers: &[&[u8]] = &[
        b"2147483647",
        b"2147483648",
        b"-2147483648",
        b"-2147483649",
        b"4294967295",
        b"4294967296",
        b"9223372036854775807",
        b"9223372036854775808",
        b"-9223372036854775808",
        b"-9223372036854775809",
        b"18446744073709551615",
        b"18446744073709551616",
        b"+2147483647",
        b"+4294967295",
        b"+9223372036854775807",
        b"+18446744073709551615",
        b"0004294967295",
        b"00018446744073709551616",
        b"-0",
        b"+0",
        b"-1",
    ];
    // Even the smallest budget gets a probe from each family.
    let mut frames = vec![Vec::new(), vec![0], vec![0xff]];
    frames.extend((253..=257).map(|len| vec![b'a'; len]));
    frames.extend([
        b"\x00\x7f\x80\xff".to_vec(),
        numbers.join(&b'\n'),
        "é€🦀\n\nline\r\nline\r".as_bytes().to_vec(),
        b"\xf0\x9f\xa6".to_vec(),
        vec![b'\n'; 64],         // newline flood
        vec![b';'; 64],          // delimiter flood
        vec![b' '; 128],         // whitespace flood
        vec![0u8; 256],          // null block
        vec![0xFFu8; 256],       // 0xFF block
        (0u8..=255u8).collect(), // full byte alphabet
        b"key=val;dup=1;dup=2;empty=;trailing=;\n".to_vec(),
        b"overflow=18446744073709551615;overflow2=99999999999999999999999;\n".to_vec(),
        b"=no_key;valid=42;bad_digits=42a;zero=0;\n".to_vec(),
    ]);
    for len in [7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129] {
        frames.push(vec![b'a'; len]);
    }
    frames.extend(numbers.iter().map(|n| n.to_vec()));
    for bytes in [
        b"\x7f".as_slice(),
        b"\x80",
        b"\n",
        b"\r",
        b"\r\n",
        b"line\n",
        b"line\r\n",
        b"line\r",
        b"line",
        b"\n\n",
        b"\r\n\r\n",
        "é€🦀".as_bytes(),
        b"\xc3(",
        b"\xc0\x80",
    ] {
        frames.push(bytes.to_vec());
    }
    frames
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

fn randomize_symbol(byte: &mut u8, rng: &mut SplitMix64) -> bool {
    let (base, count) = match *byte {
        b'a'..=b'z' => (b'a', 26),
        b'A'..=b'Z' => (b'A', 26),
        b'0'..=b'9' => (b'0', 10),
        _ => return false,
    };
    *byte = base + (*byte - base + 1 + rng.next_usize(count - 1) as u8) % count as u8;
    true
}

fn mutate_example(frame: &mut Vec<u8>, rng: &mut SplitMix64) {
    if frame.is_empty() {
        frame.push(rng.next_u64() as u8);
        return;
    }
    let start = rng.next_usize(frame.len());
    let (left, right) = frame.split_at_mut(start);
    let mut changes = 0;
    for byte in right.iter_mut().chain(left) {
        if randomize_symbol(byte, rng) {
            changes += 1;
            if changes == 4 {
                break;
            }
        }
    }
    if changes == 0 {
        frame[start] ^= 1 << rng.next_usize(8);
    }
}

fn load_custom_frames(dir: &Path) -> Result<Vec<Vec<u8>>, String> {
    let dir_error = |e| format!("cannot read corpus directory {}: {e}", dir.display());
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).map_err(dir_error)? {
        let path = entry.map_err(dir_error)?.path();
        let metadata = fs::metadata(&path)
            .map_err(|e| format!("cannot inspect corpus file {}: {e}", path.display()))?;
        if metadata.is_file() {
            paths.push(path);
        } else if !metadata.is_dir() {
            return Err(format!("not a regular corpus file: {}", path.display()));
        }
    }
    if paths.is_empty() {
        return Err(format!("no examples in corpus directory {}", dir.display()));
    }
    paths.sort();
    paths
        .into_iter()
        .map(|path| {
            fs::read(&path).map_err(|e| format!("cannot read corpus file {}: {e}", path.display()))
        })
        .collect()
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
pub fn shrink_failing_input<F>(failing: Vec<u8>, mut still_fails: F) -> Vec<u8>
where
    F: FnMut(&[u8]) -> bool,
{
    shrink_chunks(failing, |bytes| Some(still_fails(bytes)))
}

/// A missing verdict stops reduction as soon as the probe budget is spent.
pub(crate) fn shrink_chunks<T: Copy>(
    mut failing: Vec<T>,
    mut still_fails: impl FnMut(&[T]) -> Option<bool>,
) -> Vec<T> {
    if failing.is_empty() {
        return failing;
    }
    match still_fails(&[]) {
        Some(true) => return Vec::new(),
        None => return failing,
        Some(false) => {}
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
            let Some(diverges) = still_fails(&candidate) else {
                return failing;
            };
            if diverges {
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
    fn a_quarter_of_the_examples_waits_for_the_duel() {
        let dir = crate::sandbox::PrivateDir::new("koval_split").unwrap();
        let example = |i: usize| format!("example number {i}").into_bytes();
        let cfg = CorpusConfig {
            custom_corpus_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        for i in 0..7 {
            fs::write(dir.path().join(i.to_string()), example(i)).unwrap();
        }
        assert_eq!(Corpus::for_search(&cfg).unwrap().custom_count, 7);
        assert_eq!(Corpus::for_duel(&cfg, 9, 1).unwrap().held_out, 0);
        fs::write(dir.path().join("7"), example(7)).unwrap();
        let search = Corpus::for_search(&cfg).unwrap();
        let duel = Corpus::for_duel(&cfg, 9, 1).unwrap();
        assert_eq!((search.custom_count, duel.held_out), (6, 2));
        for i in 0..8 {
            let kept = i == 3 || i == 7;
            assert_eq!(search.frames.contains(&example(i)), !kept);
            assert_eq!(duel.frames.contains(&example(i)), kept);
        }
        assert_eq!(Corpus::generate(&cfg).unwrap().custom_count, 8);

        // An example set aside is not generated again, not even one as common as an empty input.
        fs::write(dir.path().join("3"), b"").unwrap();
        let search = Corpus::for_search(&cfg).unwrap();
        let duel = Corpus::for_duel(&cfg, 9, 1).unwrap();
        assert!(!search.frames.contains(&Vec::new()));
        assert!(duel.frames[..duel.custom_count].contains(&Vec::new()));
    }

    #[test]
    fn duels_do_not_repeat_the_larger_runs_of_the_search() {
        let cfg = CorpusConfig {
            seed: 7,
            property_cases: 0,
            fuzz_cases: 0,
            ..Default::default()
        };
        let search = Corpus::for_search(&cfg).unwrap();
        let mut searched = search.each_scaled(4, |_| {});
        searched.extend(search.without_boundaries().unwrap().each_scaled(4, |_| {}));
        for seed in 0..16 {
            let duel = Corpus::for_duel(&cfg, seed, 4).unwrap();
            duel.each_scaled(4, |frame| {
                assert!(!searched.contains(&frame_key(frame)), "{seed}: {frame:?}");
            });
        }
    }

    #[test]
    fn boundaries_fit_the_budget_and_duels_are_disjoint() {
        let dir = std::env::temp_dir().join(format!("rf_edges_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a"), b"-0").unwrap();
        fs::write(dir.join("b"), b"-0").unwrap();
        let cfg = CorpusConfig {
            profile: CorpusProfile::Security,
            custom_corpus_dir: Some(dir.clone()),
            ..Default::default()
        };
        let search = Corpus::generate(&cfg).unwrap();
        assert_eq!(search.frames, Corpus::generate(&cfg).unwrap().frames);
        let duel = Corpus::for_duel(&cfg, cfg.seed, 1).unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(search.custom_count, 1);
        assert_eq!(search.frames[0], b"-0");
        let seen: HashSet<_> = search.frames.iter().map(Vec::as_slice).collect();
        assert_eq!(seen.len(), 496 + 1);
        assert_eq!(seen.len(), search.frames.len());
        for len in [
            0, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 253, 254, 255, 256, 257,
        ] {
            assert!(seen.contains(vec![b'a'; len].as_slice()));
        }
        for bytes in [
            b"\x00".as_slice(),
            b"\x7f",
            b"\x80",
            b"\xff",
            b"2147483648",
            b"4294967296",
            b"-9223372036854775809",
            b"18446744073709551616",
            b"+2147483647",
            b"0004294967295",
            b"line",
            b"line\n",
            b"line\r",
            b"line\r\n",
            b"\n\n",
            "é€🦀".as_bytes(),
            b"\xc3(",
        ] {
            assert!(seen.contains(bytes));
        }
        let wire = duel.scaled_wire(2);
        assert!(
            decode_frame_slices(&wire)
                .unwrap()
                .iter()
                .all(|f| !seen.contains(f))
        );
        let tiny = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(tiny.frames.len(), 20);
        let minimum = Corpus::generate(&CorpusConfig {
            property_cases: 0,
            fuzz_cases: 0,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(minimum.frames.len(), 12);
        assert!(minimum.frames.contains(&vec![b'a'; 255]));
    }

    #[test]
    fn scaled_frames_are_unique_reproducible_and_keep_custom_shapes() {
        let dir = std::env::temp_dir().join(format!("rf_shapes_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let sample = b"alpha=1234567;beta=89012;".repeat(1024);
        fs::write(dir.join("example"), &sample).unwrap();
        let corpus = Corpus::generate(&CorpusConfig {
            custom_corpus_dir: Some(dir.clone()),
            profile: CorpusProfile::Stress,
            ..Default::default()
        })
        .unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(corpus.custom_count, 1);
        let wire = corpus.scaled_wire(6);
        assert_eq!(wire, corpus.scaled_wire(6));
        let frames = decode_frame_slices(&wire).unwrap();
        let mut seen = HashSet::new();
        for (i, frame) in frames.iter().enumerate() {
            assert!(frame.len() <= 16 || seen.insert(*frame));
            let index = i % corpus.frames.len();
            assert!(frame.len().abs_diff(corpus.frames[index].len()) <= 1);
            if index == 0 {
                assert_eq!(frame.len(), sample.len());
                let mut changes = 0;
                for (&a, &b) in frame.iter().zip(&sample) {
                    if a != b {
                        changes += 1;
                        assert!(
                            (a.is_ascii_digit() && b.is_ascii_digit())
                                || (a.is_ascii_lowercase() && b.is_ascii_lowercase())
                        );
                    }
                }
                assert_eq!(changes, if i == 0 { 0 } else { 4 });
            }
        }
        assert_eq!(frames.len(), corpus.frames.len() * 6);
        assert!(wire.len().abs_diff(corpus.encode_wire().len() * 6) < wire.len() / 10);
    }

    #[test]
    fn invalid_custom_corpus_reports_the_path() {
        let dir = std::env::temp_dir().join(format!("rf_invalid_{}", std::process::id()));
        let cfg = CorpusConfig {
            custom_corpus_dir: Some(dir.clone()),
            ..Default::default()
        };
        let check = |path: &Path| {
            assert!(
                Corpus::generate(&cfg)
                    .unwrap_err()
                    .contains(&path.display().to_string())
            )
        };
        check(&dir);
        fs::create_dir_all(&dir).unwrap();
        check(&dir);
        #[cfg(unix)]
        {
            fs::write(dir.join("good"), b"example").unwrap();
            let broken = dir.join("broken");
            std::os::unix::fs::symlink(dir.join("missing"), &broken).unwrap();
            check(&broken);
        }
        fs::remove_dir_all(dir).unwrap();
    }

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
        })
        .unwrap();
        let sec_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Security,
            ..Default::default()
        })
        .unwrap();
        let stress_c = Corpus::generate(&CorpusConfig {
            property_cases: 4,
            fuzz_cases: 4,
            profile: CorpusProfile::Stress,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(sec_c.frames.len(), std_c.frames.len() + 4);
        assert_eq!(stress_c.frames.len(), sec_c.frames.len() + 1);
        assert!(
            stress_c.frames.iter().any(|f| f.len() >= 30_000),
            "Stress profile must include >=30KB streaming frame"
        );
    }
}
