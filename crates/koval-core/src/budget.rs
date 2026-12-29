#![forbid(unsafe_code)]

//! Remembers what a program needs today and tells when a later build needs more than the noise
//! explains. Made for CI: the mark is a small file that lives with the code.

use crate::duel::{Interval, MEMORY_ROUNDS, Spread, median_interval, rss_differs};
use crate::oracle::sha256_hex;
use crate::program::{Case, Prepared, change, program_path};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Growth that is accepted when the caller says nothing, in percent.
pub const DEFAULT_LARGER_PCT: f64 = 1.0;
pub const DEFAULT_MORE_MEMORY_PCT: f64 = 5.0;
/// Fewest runs whose interval holds the median 95% of the time.
const MIN_ROUNDS: usize = 6;

/// What a program needed when the mark was taken.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    /// System and processor. Marks of another one cannot be compared.
    pub platform: String,
    /// Fingerprint of the arguments, the input, the files, the passed variables and the names of the outputs.
    pub case_sha256: String,
    pub exit_code: i32,
    pub binary_bytes: u64,
    /// Peak memory in KB, when this system can measure it.
    pub peak_memory_kb: Option<Spread>,
    /// Median time in milliseconds, with the interval that holds it.
    pub time_ms: Interval,
    /// The mark that started this file. Saving again keeps it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first: Option<Box<Mark>>,
}

/// Accepted growth in percent.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub larger: f64,
    pub more_memory: f64,
    /// Time depends on the machine, so it only counts when somebody asks for it.
    pub slower: Option<f64>,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            larger: DEFAULT_LARGER_PCT,
            more_memory: DEFAULT_MORE_MEMORY_PCT,
            slower: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetReport {
    pub mark: Mark,
    pub now: Mark,
    /// One line for each measure over its budget.
    pub exceeded: Vec<String>,
}

/// Path of every folder and file, with the fingerprint of each file, in an order that never changes.
fn folder_fingerprints(
    dir: &Path,
    name: &Path,
    found: &mut Vec<String>,
) -> Result<(), std::io::Error> {
    let mut entries = std::fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let name = name.join(entry.file_name());
        // Written with `{:?}`, two names that are not valid text stay different.
        if entry.file_type()?.is_dir() {
            found.push(format!("{name:?} folder"));
            folder_fingerprints(&entry.path(), &name, found)?;
        } else {
            found.push(format!(
                "{name:?} {}",
                sha256_hex(&std::fs::read(entry.path())?)
            ));
        }
    }
    Ok(())
}

fn fingerprint(case: &Prepared) -> Result<String, String> {
    let input = case.stdin.as_deref().map(std::fs::read).transpose();
    let input = input.map_err(|e| format!("reading the input: {e}"))?;
    let mut files = Vec::new();
    if let Some(dir) = &case.files {
        folder_fingerprints(dir, Path::new(""), &mut files)
            .map_err(|e| format!("reading the files: {e}"))?;
    }
    // Only what the user passes: the rest depends on the machine. The mark never shows a value.
    let mut env: Vec<_> = case
        .env
        .iter()
        .filter(|(name, _)| case.case.pass_env.contains(name))
        .map(|(name, value)| (name, sha256_hex(value.as_encoded_bytes())))
        .collect();
    env.sort();
    let text = format!(
        "{:?} {:?} {:?} {files:?} {env:?}",
        case.case.args,
        case.case.outputs,
        input.as_deref().map(sha256_hex)
    );
    Ok(sha256_hex(text.as_bytes()))
}

/// Writes next to `path` and then takes its place, so a full disk cannot cost the old file.
fn replace_file(path: &Path, text: &str) -> std::io::Result<()> {
    // A link stays a link: what changes is the file it names.
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let pending = path.with_file_name(name);
    std::fs::write(&pending, text)
        .and_then(|()| std::fs::rename(&pending, &path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&pending);
        })
}

/// Fails when the mark is in the folder that every run copies: saving it would change the case.
pub fn mark_is_outside(mark: &Path, case: &Case) -> Result<(), String> {
    let Some(files) = &case.files else {
        return Ok(());
    };
    let folder = match mark.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    };
    let real = |dir: &Path| {
        std::fs::canonicalize(dir).map_err(|e| format!("opening {}: {e}", dir.display()))
    };
    if real(folder)?.starts_with(real(files)?) {
        return Err(format!(
            "the mark {} is inside the folder of files, which is part of what it measures; keep it somewhere else",
            mark.display()
        ));
    }
    Ok(())
}

impl Mark {
    /// Measures a program. It has to end with the same code every time.
    pub fn take(program: &Path, case: &Case, rounds: usize) -> Result<Self, String> {
        let (program, binary_bytes) = program_path(program)?;
        let case = case.prepare()?;
        let run = case.invoke(&program, &case.case.args);
        // The first run also reads the program from disk, so its time does not count.
        let exit_code = case.run(&run)?.0.exit_code;
        let mut times = Vec::new();
        for _ in 0..rounds.max(MIN_ROUNDS) {
            let (answer, ms) = case.run(&run)?;
            if answer.exit_code != exit_code {
                return Err(format!(
                    "the program ended with code {exit_code} and then with {}",
                    answer.exit_code
                ));
            }
            times.push(ms);
        }
        let peaks: Option<Vec<u64>> = (0..MEMORY_ROUNDS)
            .map(|_| case.peak_kb(&run, exit_code))
            .collect();
        Ok(Self {
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            case_sha256: fingerprint(&case)?,
            exit_code,
            binary_bytes,
            peak_memory_kb: peaks.and_then(Spread::of),
            time_ms: median_interval(times),
            first: None,
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading the mark {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("{} is not a mark of KOVAL: {e}", path.display()))
    }

    /// Replaces the mark in `path`. The first one stays inside, unless `restart` is set or it was
    /// taken in another way.
    pub fn save(&mut self, path: &Path, restart: bool) -> Result<(), String> {
        // A mistyped path must not cost somebody a file.
        if path.exists() {
            let mut old = Self::load(path).map_err(|e| format!("it was not replaced: {e}"))?;
            let old_memory = old.peak_memory_kb;
            let mut first = old.first.take().unwrap_or_else(|| Box::new(old));
            // Growth counts from the first mark that could measure memory.
            first.peak_memory_kb = first.peak_memory_kb.or(old_memory).or(self.peak_memory_kb);
            let same = (&first.platform, &first.case_sha256, first.exit_code)
                == (&self.platform, &self.case_sha256, self.exit_code);
            self.first = (same && !restart).then_some(first);
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        replace_file(path, &(json + "\n"))
            .map_err(|e| format!("writing the mark {}: {e}", path.display()))
    }

    /// Compares a new measurement with this mark. `Err` when they cannot be compared, which must
    /// never look like a pass.
    pub fn check(&self, now: Self, budget: &Budget) -> Result<BudgetReport, String> {
        let limits = [Some(budget.larger), Some(budget.more_memory), budget.slower];
        if limits.iter().flatten().any(|p| !p.is_finite() || *p < 0.0) {
            return Err("limits are percentages from 0 up".into());
        }
        if self.platform != now.platform {
            return Err(format!(
                "the mark was taken on {} and this is {}",
                self.platform, now.platform
            ));
        }
        if self.case_sha256 != now.case_sha256 {
            return Err(
                "the mark was taken with other arguments, input, files, variables or outputs"
                    .into(),
            );
        }
        if self.exit_code != now.exit_code {
            return Err(format!(
                "the program ends with code {} and ended with {} when the mark was taken",
                now.exit_code, self.exit_code
            ));
        }
        for mark in std::iter::once(self).chain(self.first.as_deref()) {
            let peak = mark.peak_memory_kb;
            if peak.is_some_and(|peak| peak.low > peak.median || peak.median > peak.high) {
                return Err("the mark is damaged: its memory is not in order".into());
            }
            let time = mark.time_ms;
            if time.low > time.median || time.median > time.high {
                return Err("the mark is damaged: its time is not in order".into());
            }
        }
        match (&self.peak_memory_kb, &now.peak_memory_kb) {
            (Some(_), None) => return Err("memory cannot be measured here any more".into()),
            (None, Some(_)) => {
                return Err("the mark has no memory in it; save it again here".into());
            }
            _ => {}
        }
        let mut exceeded = self.over(&now, budget);
        if exceeded.is_empty()
            && let Some(first) = &self.first
        {
            // Small steps that fit one by one can add up.
            exceeded = first.over(&now, budget);
            for why in &mut exceeded {
                why.push_str(" since the first mark; `--save --restart` accepts it");
            }
        }
        Ok(BudgetReport {
            mark: self.clone(),
            now,
            exceeded,
        })
    }

    /// One line for each measure that grew more than the budget and the noise.
    fn over(&self, now: &Self, budget: &Budget) -> Vec<String> {
        let over = |before: f64, after: f64, limit: f64| (after - before) * 100.0 > limit * before;
        let mut exceeded = Vec::new();
        let (before, after) = (self.binary_bytes, now.binary_bytes);
        if over(before as f64, after as f64, budget.larger) {
            exceeded.push(format!(
                "size: {}, the limit is +{}%",
                change(before, after, "bytes"),
                budget.larger
            ));
        }
        // The middle run has to be above every old one, or it may be noise.
        if let (Some(before), Some(after)) = (&self.peak_memory_kb, &now.peak_memory_kb)
            && after.median > before.high
            && rss_differs(before.median, after.median)
            && over(
                before.median as f64,
                after.median as f64,
                budget.more_memory,
            )
        {
            exceeded.push(format!(
                "memory: {}, the limit is +{}%",
                change(before.median, after.median, "KB"),
                budget.more_memory
            ));
        }
        if let Some(limit) = budget.slower
            && now.time_ms.low > self.time_ms.high
            && over(self.time_ms.median, now.time_ms.median, limit)
        {
            exceeded.push(format!(
                "time: {:.2} -> {:.2} ms, the limit is +{limit}%",
                self.time_ms.median, now.time_ms.median
            ));
        }
        exceeded
    }

    fn lines(&self) -> [String; 3] {
        [
            format!("Size     {} bytes", self.binary_bytes),
            self.peak_memory_kb.map_or_else(
                || "Memory   could not be measured".into(),
                |peak| format!("Memory   {} KB", peak.median),
            ),
            format!("Time     {:.2} ms", self.time_ms.median),
        ]
    }

    pub fn summary(&self) -> String {
        self.lines().join("\n")
    }
}

impl BudgetReport {
    pub fn summary(&self) -> String {
        let (before, now) = (&self.mark, &self.now);
        let mut lines = vec![format!(
            "Size     {}",
            change(before.binary_bytes, now.binary_bytes, "bytes")
        )];
        lines.push(match (&before.peak_memory_kb, &now.peak_memory_kb) {
            (Some(a), Some(b)) => format!("Memory   {}", change(a.median, b.median, "KB")),
            _ => "Memory   not in the mark".into(),
        });
        lines.push(format!(
            "Time     {:.2} -> {:.2} ms",
            before.time_ms.median, now.time_ms.median
        ));
        if self.exceeded.is_empty() {
            lines.push("Within the budget".into());
        }
        lines.extend(self.exceeded.iter().map(|why| format!("Over     {why}")));
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(bytes: u64, memory: [u64; 3], time: [f64; 3]) -> Mark {
        Mark {
            platform: "test".into(),
            case_sha256: "case".into(),
            exit_code: 0,
            binary_bytes: bytes,
            peak_memory_kb: Spread::of(memory.to_vec()),
            time_ms: Interval {
                low: time[0],
                median: time[1],
                high: time[2],
            },
            first: None,
        }
    }

    #[test]
    fn only_growth_beyond_the_noise_and_the_limit_is_reported() {
        let old = mark(1000, [9900, 10_000, 10_100], [9.0, 10.0, 11.0]);
        let over = |now: Mark, budget: &Budget| old.check(now, budget).unwrap().exceeded.len();
        let usual = Budget::default();
        assert_eq!(over(old.clone(), &usual), 0);
        assert_eq!(
            over(mark(1010, [9900, 10_000, 10_100], [9.0; 3]), &usual),
            0
        );
        assert_eq!(
            over(mark(1011, [9900, 10_000, 10_100], [9.0; 3]), &usual),
            1
        );
        // One low run does not hide the others.
        assert_eq!(
            over(mark(1000, [10_000, 12_000, 13_000], [9.0; 3]), &usual),
            1
        );
        let unsteady = mark(1000, [9900, 10_000, 13_000], [9.0; 3]);
        let now = mark(1000, [12_000; 3], [9.0; 3]);
        assert!(unsteady.check(now, &usual).unwrap().exceeded.is_empty());
        assert_eq!(
            over(mark(1000, [11_000, 12_000, 13_000], [9.0; 3]), &usual),
            1
        );
        assert_eq!(
            over(mark(1000, [10_200, 10_300, 10_400], [9.0; 3]), &usual),
            0
        );
        let slow = mark(1000, [10_000; 3], [19.0, 20.0, 21.0]);
        assert_eq!(over(slow.clone(), &usual), 0, "time was not asked for");
        let timed = Budget {
            slower: Some(20.0),
            ..usual
        };
        assert_eq!(over(slow, &timed), 1);
    }

    #[test]
    fn growth_of_exactly_the_limit_fits() {
        let budget = Budget {
            larger: 13.0,
            ..Budget::default()
        };
        let old = mark(10_000, [1000; 3], [10.0; 3]);
        let over = |bytes| {
            let now = mark(bytes, [1000; 3], [10.0; 3]);
            old.check(now, &budget).unwrap().exceeded.len()
        };
        assert_eq!((over(11_300), over(11_301)), (0, 1));
    }

    #[test]
    fn small_steps_add_up_even_when_the_mark_is_saved_again() {
        let dir = crate::sandbox::PrivateDir::new("koval_budget").unwrap();
        let path = dir.path().join("mark.json");
        let at = |kb: u64| mark(1000, [kb; 3], [10.0; 3]);
        let check = |kb: u64| {
            let old = Mark::load(&path).unwrap();
            old.check(at(kb), &Budget::default()).unwrap().exceeded
        };
        at(2048).save(&path, false).unwrap();
        assert!(check(2248).is_empty());
        at(2248).save(&path, false).unwrap();
        let why = check(2448);
        assert!(why.len() == 1 && why[0].contains("since the first mark"));
        // Saving once more does not hide it, and saying so does.
        at(2448).save(&path, false).unwrap();
        assert_eq!(check(2448).len(), 1);
        at(2448).save(&path, true).unwrap();
        assert!(check(2448).is_empty());
    }

    #[test]
    fn memory_counts_from_the_first_mark_that_has_it() {
        let dir = crate::sandbox::PrivateDir::new("koval_budget").unwrap();
        let path = dir.path().join("mark.json");
        let at = |kb: u64| mark(1000, [kb; 3], [10.0; 3]);
        let mut without = at(1);
        without.peak_memory_kb = None;
        without.save(&path, false).unwrap();
        at(10_000).save(&path, false).unwrap();
        at(10_400).save(&path, false).unwrap();
        let old = Mark::load(&path).unwrap();
        let report = old.check(at(10_800), &Budget::default()).unwrap();
        assert!(report.exceeded.len() == 1 && report.exceeded[0].contains("since the first mark"));
        // Nothing is left next to the mark.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn names_that_are_not_text_stay_different() {
        use std::os::unix::ffi::OsStrExt;
        let print = |name: &[u8]| {
            let dir = crate::sandbox::PrivateDir::new("koval_budget").unwrap();
            std::fs::write(dir.path().join(std::ffi::OsStr::from_bytes(name)), "x").unwrap();
            let mut found = Vec::new();
            folder_fingerprints(dir.path(), Path::new(""), &mut found).unwrap();
            found
        };
        assert_ne!(print(b"a\xfe"), print(b"a\xfd"));
    }

    #[test]
    fn a_mark_notices_other_files_and_never_replaces_something_else() {
        let dir = crate::sandbox::PrivateDir::new("koval_budget").unwrap();
        let files = dir.path().join("files");
        std::fs::create_dir_all(files.join("sub")).unwrap();
        let case = Case {
            files: Some(files.clone()),
            timeout_ms: 1000,
            ..Default::default()
        };
        let print = |text: &str| {
            std::fs::write(files.join("sub/data"), text).unwrap();
            fingerprint(&case.prepare().unwrap()).unwrap()
        };
        let first = print("one");
        assert_ne!(first, print("two"));
        assert_eq!(first, print("one"));
        std::fs::create_dir(files.join("empty")).unwrap();
        assert_ne!(first, print("one"), "an empty folder also counts");
        std::fs::remove_dir(files.join("empty")).unwrap();
        let mut passes = case.clone();
        passes.pass_env = vec!["PATH".into()];
        let mut passes = passes.prepare().unwrap();
        let with_path = fingerprint(&passes).unwrap();
        assert_ne!(first, with_path);
        let path = passes.env.iter_mut().find(|(name, _)| name == "PATH");
        path.unwrap().1 = "other".into();
        assert_ne!(with_path, fingerprint(&passes).unwrap());

        assert!(mark_is_outside(&files.join("mark.json"), &case).is_err());
        assert!(mark_is_outside(&files.join("sub/mark.json"), &case).is_err());
        assert!(mark_is_outside(&dir.path().join("mark.json"), &case).is_ok());

        let mut new = mark(1, [1; 3], [1.0; 3]);
        let path = dir.path().join("mark.json");
        new.save(&path, false).unwrap();
        new.save(&path, false).unwrap();
        std::fs::write(&path, "[package]").unwrap();
        assert!(new.save(&path, false).unwrap_err().contains("not replaced"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[package]");
    }

    #[test]
    fn what_cannot_be_compared_is_an_error_and_not_a_pass() {
        let old = mark(1000, [1000; 3], [10.0; 3]);
        let budget = Budget::default();
        for change in [
            |m: &mut Mark| m.platform = "other".into(),
            |m: &mut Mark| m.case_sha256 = "other".into(),
            |m: &mut Mark| m.exit_code = 1,
            |m: &mut Mark| m.peak_memory_kb = None,
        ] {
            let mut now = old.clone();
            change(&mut now);
            assert!(old.check(now, &budget).is_err());
        }
        let mut without = old.clone();
        without.peak_memory_kb = None;
        assert!(without.check(old.clone(), &budget).is_err());
        let mut damaged = old.clone();
        damaged.peak_memory_kb.as_mut().unwrap().low = 9999;
        assert!(damaged.check(old.clone(), &budget).is_err());
        let mut unordered = old.clone();
        unordered.time_ms.low = 9999.0;
        assert!(unordered.check(old.clone(), &budget).is_err());
        let mut inside = old.clone();
        inside.first = Some(Box::new(unordered));
        assert!(inside.check(old.clone(), &budget).is_err());
        let wrong = Budget {
            larger: f64::NAN,
            ..budget
        };
        assert!(old.check(old.clone(), &wrong).is_err());
    }
}
