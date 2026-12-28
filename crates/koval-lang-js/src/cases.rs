#![forbid(unsafe_code)]

//! The inputs of a JavaScript kernel and the variations made from them.

use koval_core::corpus::SplitMix64;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;

const FUZZED_CASES: usize = 300;
/// Calls repeated until the engine has optimized the code.
const WARM_UP_CASES: usize = 64;
const WARM_UP_MS: u64 = 120;
/// Text that breaks shortcuts: marks on their own, letters that change length or shape when they
/// are lowercased, characters outside the basic plane and a lone surrogate (see mutate).
const AWKWARD: [&str; 14] = [
    "\u{301}",
    "ñ",
    "Ñ",
    "İ",
    "ß",
    "Σ",
    "ς",
    "ﬁ",
    "\u{1F980}",
    "\u{E000}",
    "가",
    "\u{212A}",
    "\0",
    "É",
];

/// Contents of a `cases.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Cases {
    /// Values used by many calls, like a list of documents. An argument `"$name"` stands for one.
    #[serde(default)]
    shared: Map<String, Value>,
    /// Set it when the page never edits the shared values. Otherwise the calls are repeated after
    /// editing them, to catch a candidate that answers from an old copy.
    #[serde(default)]
    shared_is_immutable: bool,
    /// The arguments of each call.
    cases: Vec<Vec<Value>>,
}

/// What one Node process has to do.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Job {
    mode: &'static str,
    shared: Map<String, Value>,
    shared_is_immutable: bool,
    cases: Vec<Vec<Value>>,
    original_cases: usize,
    warm_up: Vec<Vec<Value>>,
    sample: Vec<Vec<Value>>,
    warm_up_ms: u64,
    /// Whether every timed call has inputs the kernel did not get before.
    #[serde(skip)]
    unseen_sample: bool,
}

impl Job {
    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }

    pub(crate) fn screening_input(&mut self) -> Result<Vec<u8>, String> {
        let mode = self.mode;
        self.mode = "screen";
        let input = self.encode();
        self.mode = mode;
        input
    }

    pub(crate) fn retain_valid(&mut self, valid: &[bool]) -> Result<(), String> {
        if valid.len()
            != self.cases.len() - self.original_cases + self.warm_up.len() + self.sample.len()
        {
            return Err("wrong number of screening results".into());
        }
        let mut keep = std::iter::repeat_n(true, self.original_cases).chain(valid.iter().copied());
        self.cases.retain(|_| keep.next() == Some(true));
        self.warm_up.retain(|_| keep.next() == Some(true));
        self.sample.retain(|_| keep.next() == Some(true));
        if self.mode == "bench" {
            if self.warm_up.is_empty() {
                self.warm_up.clone_from(&self.cases);
            }
            if self.sample.is_empty() {
                self.sample.clone_from(&self.cases);
                self.unseen_sample = false;
            }
        }
        Ok(())
    }

    pub(crate) fn sample_len(&self) -> usize {
        self.sample.len()
    }

    pub(crate) fn calls(&self) -> usize {
        self.cases.len()
    }

    pub(crate) fn has_unseen_sample(&self) -> bool {
        self.unseen_sample
    }
}

/// Whether the driver would read `text`, as it is or without the escapes of [`mutate`], as the name
/// of a shared value.
fn names_shared(text: &str, shared: &Map<String, Value>) -> bool {
    text.strip_prefix('$').is_some_and(|name| {
        shared.contains_key(name)
            || shared.contains_key(&name.replace("\u{E000}\u{E000}", "\u{E000}"))
    })
}

/// Changes every text of `value` with `change`, except the names of shared values. A text never
/// becomes one of those names.
fn change_texts(
    value: &mut Value,
    shared: &Map<String, Value>,
    change: &mut dyn FnMut(&mut String),
) {
    match value {
        Value::String(text) => {
            if !text
                .strip_prefix('$')
                .is_some_and(|name| shared.contains_key(name))
            {
                change(text);
                while names_shared(text, shared) {
                    text.push(' ');
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                change_texts(item, shared, change);
            }
        }
        Value::Object(fields) => {
            for item in fields.values_mut() {
                change_texts(item, shared, change);
            }
        }
        _ => {}
    }
}

/// One edit somebody could make to a text.
fn mutate(text: &mut String, rng: &mut SplitMix64) {
    let mut chars: Vec<char> = text.chars().collect();
    let at = rng.next_usize(chars.len() + 1);
    let mut surrogate = None;
    match rng.next_usize(6) {
        0 => chars.truncate(at),
        1 => chars = text.to_uppercase().chars().collect(),
        2 => chars.insert(at, ' '),
        3 => chars.extend_from_within(..at),
        _ => {
            let awkward = AWKWARD[rng.next_usize(AWKWARD.len())];
            if awkward == "\u{E000}" {
                surrogate = Some(at);
            }
            chars.splice(at..at, awkward.chars());
        }
    }
    // Only fuzzed strings use escapes: double a literal marker and tag a lone surrogate.
    text.clear();
    for (i, ch) in chars.into_iter().enumerate() {
        text.push(ch);
        if ch == '\u{E000}' {
            text.push(if surrogate == Some(i) { 's' } else { ch });
        }
    }
}

/// Same words in another order: a new input that costs about the same.
fn shuffle_words(text: &mut String, rng: &mut SplitMix64) {
    let mut words: Vec<&str> = text.split(' ').collect();
    for i in (1..words.len()).rev() {
        words.swap(i, rng.next_usize(i + 1));
    }
    *text = words.join(" ");
}

impl Cases {
    pub fn parse(json: &str) -> Result<Self, String> {
        let cases: Self = serde_json::from_str(json).map_err(|e| format!("cases file: {e}"))?;
        if cases.cases.is_empty() {
            return Err("cases file: `cases` is empty".into());
        }
        Ok(cases)
    }

    fn vary(
        &self,
        count: usize,
        seed: u64,
        change: fn(&mut String, &mut SplitMix64),
    ) -> Vec<Vec<Value>> {
        let mut rng = SplitMix64::new(seed);
        (0..count)
            .map(|i| {
                let mut args = self.cases[i % self.cases.len()].clone();
                for arg in &mut args {
                    change_texts(arg, &self.shared, &mut |text| change(text, &mut rng));
                }
                args
            })
            .collect()
    }

    fn job(&self, mode: &'static str) -> Job {
        Job {
            mode,
            shared: self.shared.clone(),
            shared_is_immutable: self.shared_is_immutable,
            cases: self.cases.clone(),
            original_cases: self.cases.len(),
            warm_up: Vec::new(),
            sample: Vec::new(),
            warm_up_ms: WARM_UP_MS,
            unseen_sample: true,
        }
    }

    pub(crate) fn verify_job(&self, seed: u64) -> Job {
        let mut job = self.job("verify");
        job.cases.extend(self.vary(FUZZED_CASES, seed, mutate));
        job
    }

    // Compare the arguments the kernel receives, including references to shared values.
    fn resolved<'a>(&'a self, args: &'a [Value]) -> Vec<&'a Value> {
        args.iter()
            .map(|arg| {
                arg.as_str()
                    .and_then(|s| s.strip_prefix('$'))
                    .and_then(|name| self.shared.get(name))
                    .unwrap_or(arg)
            })
            .collect()
    }

    pub(crate) fn bench_job(&self, seed: u64, sample: usize) -> Job {
        let mut job = self.job("bench");
        job.warm_up = self.vary(WARM_UP_CASES, seed ^ 1, shuffle_words);
        job.sample = self.vary(sample, seed, shuffle_words);

        let mut seen: HashSet<_> = job
            .cases
            .iter()
            .chain(&job.warm_up)
            .map(|args| self.resolved(args))
            .collect();
        let mut suffix = seed % 10_000;
        for args in &mut job.sample {
            // Shuffling a short text can exhaust its permutations.
            while seen.contains(&self.resolved(args)) {
                let mut changed = false;
                for arg in &mut *args {
                    change_texts(arg, &self.shared, &mut |text| {
                        if !changed {
                            text.push_str(&format!(" {suffix}"));
                            changed = true;
                        }
                    });
                    if changed {
                        break;
                    }
                }
                if !changed {
                    // Without text of its own there is nothing to vary: the report says so.
                    job.unseen_sample = false;
                    break;
                }
                suffix += 1;
            }
            seen.insert(self.resolved(args));
        }
        job
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variations_change_texts_but_not_the_names_of_shared_values() {
        let cases = Cases::parse(
            r#"{"shared": {"docs": ["a b"]}, "cases": [["$docs", "uno dos tres cuatro cinco"]]}"#,
        )
        .unwrap();
        let job = cases.verify_job(7);
        assert_eq!(job.calls(), 1 + FUZZED_CASES);
        assert!(job.cases.iter().all(|args| args[0] == "$docs"));
        assert!(job.cases[1..].iter().any(|args| args[1] != job.cases[0][1]));
    }

    #[test]
    fn variations_never_become_the_name_of_a_shared_value() {
        for json in [
            r#"{"shared":{"q 7":[1,2]},"cases":[["$q"]]}"#,
            r#"{"shared":{"b a":[1]},"cases":[["$a b"], ["$b a"]]}"#,
            "{\"shared\":{\"\u{E000}\u{E000}\":[1]},\"cases\":[[\"$\u{E000}\"]]}",
            "{\"shared\":{\"\u{E000}\":[1]},\"cases\":[[\"$\"]]}",
        ] {
            let cases = Cases::parse(json).unwrap();
            for seed in 0..64 {
                let (verify, bench) = (cases.verify_job(seed), cases.bench_job(seed, 8));
                let varied = verify.cases[cases.cases.len()..].iter();
                for (i, args) in varied.enumerate() {
                    let original = &cases.cases[i % cases.cases.len()];
                    assert!(
                        args == original || !names_shared(args[0].as_str().unwrap(), &cases.shared)
                    );
                }
                for (i, args) in bench.sample.iter().enumerate() {
                    let original = &cases.cases[i % cases.cases.len()];
                    assert!(
                        args == original || !names_shared(args[0].as_str().unwrap(), &cases.shared)
                    );
                }
            }
        }
    }

    #[test]
    fn hot_samples_are_unique_even_for_one_word() {
        let cases = Cases::parse(r#"{"cases":[["hello"]]}"#).unwrap();
        let job = cases.bench_job(7, 128);
        let mut seen: HashSet<_> = job.cases.iter().chain(&job.warm_up).collect();
        assert!(job.has_unseen_sample());
        assert!(job.sample.iter().all(|args| seen.insert(args)));
    }

    #[test]
    fn samples_avoid_shared_values_after_resolution() {
        let cases =
            Cases::parse(r#"{"shared":{"s":"hello 7"},"cases":[["hello"],["$s"]]}"#).unwrap();
        let job = cases.bench_job(7, 1);
        assert_ne!(job.sample[0][0], "hello 7");
    }

    #[test]
    fn repeated_samples_are_timed_but_not_called_unseen() {
        for text in [
            r#"{"shared":{"xs":[1,2]},"cases":[["$xs"]]}"#,
            r#"{"cases":[[1],[2]]}"#,
        ] {
            let job = Cases::parse(text).unwrap().bench_job(7, 64);
            assert!(!job.has_unseen_sample());
            assert_eq!(job.sample.len(), 64);
        }
    }

    #[test]
    fn a_misspelled_field_is_an_error() {
        assert!(Cases::parse(r#"{"case": []}"#).is_err());
        assert!(Cases::parse(r#"{"cases": []}"#).is_err());
    }
}
