#![forbid(unsafe_code)]

//! The inputs of a JavaScript kernel and the variations made from them.

use redforge_core::corpus::SplitMix64;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const FUZZED_CASES: usize = 300;
/// Calls repeated until the engine has optimized the code.
const WARM_UP_CASES: usize = 64;
const WARM_UP_MS: u64 = 120;
/// Text that breaks shortcuts: marks on their own, letters that change length or shape when they
/// are lowercased, characters outside the basic plane and half of one (U+E000, see the driver).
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
}

impl Job {
    pub(crate) fn calls(&self) -> usize {
        self.cases.len()
    }
}

/// Changes every text of `value` with `change`, except the names of shared values.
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
    match rng.next_usize(6) {
        0 => chars.truncate(at),
        1 => chars = text.to_uppercase().chars().collect(),
        2 => chars.insert(at, ' '),
        3 => chars.extend_from_within(..at),
        _ => {
            let awkward = AWKWARD[rng.next_usize(AWKWARD.len())];
            chars.splice(at..at, awkward.chars());
        }
    }
    *text = chars.into_iter().collect();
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
        }
    }

    pub(crate) fn verify_job(&self, seed: u64) -> Job {
        let mut job = self.job("verify");
        job.cases.extend(self.vary(FUZZED_CASES, seed, mutate));
        job
    }

    pub(crate) fn bench_job(&self, seed: u64, sample: usize) -> Job {
        let mut job = self.job("bench");
        job.warm_up = self.vary(WARM_UP_CASES, seed ^ 1, shuffle_words);
        job.sample = self.vary(sample, seed, shuffle_words);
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
    fn a_misspelled_field_is_an_error() {
        assert!(Cases::parse(r#"{"case": []}"#).is_err());
        assert!(Cases::parse(r#"{"cases": []}"#).is_err());
    }
}
