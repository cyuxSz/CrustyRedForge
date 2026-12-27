#![forbid(unsafe_code)]

//! The arena table of each README is written from `docs/readme/arena.json`, a report as `redforge
//! arena --report-json` saves it. After replacing that file, this writes the tables again:
//!
//! `REDFORGE_UPDATE_README=1 cargo test -p redforge-core --test readme_figures`

use redforge_core::arena::ArenaReport;
use redforge_core::duel::Verdict;
use std::path::Path;

const START: &str = "<!-- arena table: generated, see readme_figures.rs -->\n";
const END: &str = "<!-- end of arena table -->";

/// The words of a table, in the language of its page.
struct Words {
    page: &'static str,
    head: &'static str,
    original: &'static str,
    tie: &'static str,
    winner: &'static str,
}

const PAGES: [Words; 2] = [
    Words {
        page: "README.md",
        head: "ID | Language | Compiler | Median | Speedup [95%] | Without startup | Peak RSS | Binary",
        original: "the original",
        tie: "tie",
        winner: "winner",
    },
    Words {
        page: "docs/readme/README_es.md",
        head: "ID | Lenguaje | Compilador | Mediana | Mejora [95 %] | Sin arranque | Pico de RAM | Binario",
        original: "el original",
        tie: "empate",
        winner: "gana",
    },
];

fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

fn table(report: &ArenaReport, words: &Words) -> String {
    let kb = |rss: Option<u64>| {
        rss.filter(|&rss| rss > 0)
            .map_or_else(|| "—".into(), |rss| format!("`{} KB`", thousands(rss)))
    };
    let mut out = format!(
        "| {} |\n| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n",
        words.head
    );
    out.push_str(&format!(
        "| — | `{}` | *{}* | `{:.3} ms` | — | — | {} | `{} B` |\n",
        report.baseline_language.as_str(),
        words.original,
        report.baseline_ms,
        kb(Some(report.baseline_rss_kb)),
        thousands(report.baseline_bytes),
    ));
    for entry in &report.entries {
        let duel = entry.duel.as_ref().expect("a published entry has a duel");
        let speedup = &duel.speedup;
        let mut result = format!(
            "`{:.2}x [{:.2}, {:.2}]`",
            speedup.median, speedup.low, speedup.high
        );
        if duel.verdict == Verdict::Tie {
            result.push_str(&format!(" {}", words.tie));
        }
        if report.winner_id.as_ref() == Some(&entry.id) {
            result = format!("**{result} {}**", words.winner);
        }
        out.push_str(&format!(
            "| `{}` | `{}` | `{}` | `{:.3} ms` | {result} | {} | {} | `{} B` |\n",
            entry.id,
            entry.language.as_str(),
            entry.compiler_used,
            entry.median_ms.expect("a published entry has a time"),
            duel.compute_speedup
                .map_or_else(|| "—".into(), |s| format!("`{s:.2}x`")),
            kb(entry.peak_rss_kb),
            thousands(entry.binary_bytes.expect("a published entry has a size")),
        ));
    }
    out.push_str(&format!(
        "\n`{}` · `{}` · `{}` × {} · SHA-256 `{}…` · `{}`\n",
        report.security_profile.as_str(),
        report.corpus_profile,
        report.corpus_frames,
        report.bench_scale,
        &report.baseline_sha256[..16],
        report.toolchain.sandbox,
    ));
    out
}

#[test]
fn readme_tables_match_the_measured_report() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let data = std::fs::read_to_string(root.join("docs/readme/arena.json")).unwrap();
    let report: ArenaReport = serde_json::from_str(&data).unwrap();
    assert_eq!(report.failures(), Vec::<String>::new());
    for words in &PAGES {
        let path = root.join(words.page);
        let raw = std::fs::read_to_string(&path).unwrap();
        let text = raw.replace("\r\n", "\n");
        let (before, rest) = text.split_once(START).expect(words.page);
        let (written, after) = rest.split_once(END).expect(words.page);
        let measured = table(&report, words);
        if std::env::var_os("REDFORGE_UPDATE_README").is_some() {
            let mut new = format!("{before}{START}{measured}{END}{after}");
            if raw.contains("\r\n") {
                new = new.replace('\n', "\r\n");
            }
            std::fs::write(&path, new).unwrap();
        } else {
            assert_eq!(written, measured, "{} is out of date", words.page);
        }
    }
}
