#![forbid(unsafe_code)]

//! Two tabs: the arena, with the margin of error of every comparison, and the compilers.

use super::*;
use redforge_core::arena::{ArenaConfig, ArenaEntry, ArenaReport, run_arena};
use redforge_core::contract::Backend;
use redforge_core::duel::{Interval, Verdict};
use redforge_core::installer;

type Entry = (Language, Option<Backend>, PathBuf);

pub(crate) struct ArenaState {
    /// One candidate file per line.
    files: String,
    rx: Option<Receiver<Result<ArenaReport, String>>>,
    outcome: Option<Result<ArenaReport, String>>,
}

impl Default for ArenaState {
    fn default() -> Self {
        Self {
            files: "examples/kernels/blood_candidate/src/main.blood\n\
                    examples/kernels/zig_candidate/src/main.zig\n\
                    examples/kernels/c_candidate/src/main.c\n\
                    examples/kernels/go_candidate/src/main.go"
                .into(),
            rx: None,
            outcome: None,
        }
    }
}

/// Reads the list of files. Blank lines are ignored; a file whose language is unknown is an error,
/// because it would otherwise be compiled as Rust.
fn parse_files(text: &str) -> Result<Vec<Entry>, String> {
    let mut entries = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let path = PathBuf::from(line);
        let language = Language::from_path(&path);
        if language == Language::Rust && path.extension().is_none_or(|e| e != "rs") {
            return Err(format!("{line}: no language uses this extension"));
        }
        entries.push((language, None, path));
    }
    if entries.is_empty() {
        return Err("add at least one candidate file".into());
    }
    Ok(entries)
}

/// Largest speedup the chart has to show, so every interval fits.
fn chart_limit(entries: &[ArenaEntry]) -> f64 {
    entries
        .iter()
        .filter_map(|e| Some(e.duel.as_ref()?.speedup.high))
        .filter(|high| high.is_finite())
        .fold(2.0, f64::max)
}

fn verdict_text(verdict: Verdict) -> (&'static str, Color32) {
    match verdict {
        Verdict::Faster => ("FASTER", PASS_EMERALD),
        Verdict::Slower => ("SLOWER", BLOOD_CRIMSON),
        Verdict::Tie => ("TIE: inside the noise", WARN_AMBER),
    }
}

/// The interval as a bar with its median, over the line where nothing changes (1x).
fn draw_interval(ui: &mut egui::Ui, speedup: Interval, limit: f64, color: Color32) {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 16.0), egui::Sense::hover());
    let at = |value: f64| {
        rect.left() + rect.width() * (value.clamp(0.0, limit) / limit.max(f64::EPSILON)) as f32
    };
    let painter = ui.painter_at(rect);
    let vertical = |x: f32, width: f32, color: Color32| {
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            Stroke::new(width, color),
        );
    };
    painter.line_segment(
        [
            egui::pos2(rect.left(), rect.center().y),
            egui::pos2(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0_f32, BORDER_HAIRLINE),
    );
    vertical(at(1.0), 1.0, TEXT_MUTED);
    painter.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(at(speedup.low), rect.center().y - 3.0),
            egui::pos2(at(speedup.high), rect.center().y + 3.0),
        ),
        CornerRadius::ZERO,
        color.gamma_multiply(0.5),
    );
    vertical(at(speedup.median), 3.0, color);
}

fn line(ui: &mut egui::Ui, text: impl Into<String>, size: f32, color: Color32) {
    ui.label(
        RichText::new(text)
            .font(FontId::monospace(size))
            .color(color),
    );
}

fn render_entry(ui: &mut egui::Ui, entry: &ArenaEntry, winner: bool, limit: f64) {
    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            line(ui, &entry.id, 15.0, TEXT_PRIMARY);
            line(
                ui,
                format!(
                    "{} · {} · [{}]",
                    entry.language.as_str().to_uppercase(),
                    entry.compiler_used,
                    entry.safety_guarantee
                ),
                10.5,
                TEXT_MUTED,
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if winner {
                    line(ui, "WINNER", 12.0, BLOOD_SPECULAR);
                }
                let (text, color) = if entry.gate1_passed {
                    ("BIT-EXACT", PASS_EMERALD)
                } else {
                    ("REJECTED", BLOOD_CRIMSON)
                };
                line(ui, text, 10.5, color);
            });
        });
        if let Some(duel) = &entry.duel {
            let (text, color) = verdict_text(duel.verdict);
            draw_interval(ui, duel.speedup, limit, color);
            line(
                ui,
                format!(
                    "{:.2}x, between {:.2}x and {:.2}x (95%, {} rounds)  |  {text}",
                    duel.speedup.median, duel.speedup.low, duel.speedup.high, duel.rounds
                ),
                11.5,
                color,
            );
        }
        let mut facts = Vec::new();
        facts.extend(entry.median_ms.map(|ms| format!("median {ms:.3} ms")));
        facts.extend(entry.peak_rss_kb.map(|kb| format!("{kb} KB RSS")));
        facts.extend(entry.binary_bytes.map(|b| format!("{b} B")));
        if !facts.is_empty() {
            line(ui, facts.join("  |  "), 10.5, TEXT_MUTED);
        }
        if let Some(error) = &entry.error {
            line(ui, error, 10.5, BLOOD_CRIMSON);
        }
    });
    ui.add_space(6.0);
}

fn render_report(ui: &mut egui::Ui, report: &ArenaReport) {
    let name = |id: &Option<String>| id.clone().unwrap_or_else(|| "the original".into());
    let best = &report.best_by_goal;
    card_frame().show(ui, |ui| {
        line(
            ui,
            format!(
                "ORIGINAL ({}): {:.3} ms  |  {} KB RSS  |  {} B",
                report.baseline_language.as_str().to_uppercase(),
                report.baseline_ms,
                report.baseline_rss_kb,
                report.baseline_bytes
            ),
            11.0,
            TEXT_MUTED,
        );
        line(
            ui,
            format!("WINNER: {}", name(&report.winner_id)),
            13.0,
            TEXT_PRIMARY,
        );
        line(
            ui,
            format!(
                "BEST BY GOAL: time {}  |  memory {}  |  size {}",
                name(&best.time),
                name(&best.memory),
                name(&best.size)
            ),
            11.0,
            TEXT_PRIMARY,
        );
    });
    ui.add_space(8.0);
    let limit = chart_limit(&report.entries);
    for entry in &report.entries {
        let winner = report.winner_id.as_deref() == Some(entry.id.as_str());
        render_entry(ui, entry, winner, limit);
    }
}

impl ArenaState {
    pub(crate) fn running(&self) -> bool {
        self.rx.is_some()
    }

    /// Takes the result when the arena has finished, also if its thread died.
    pub(crate) fn drain(&mut self) {
        let Some(rx) = &self.rx else { return };
        let outcome = match rx.try_recv() {
            Ok(outcome) => outcome,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err("the arena stopped unexpectedly".into()),
        };
        self.outcome = Some(outcome);
        self.rx = None;
    }

    fn start(&mut self, mut cfg: ArenaConfig, ctx: &egui::Context) {
        let entries = match parse_files(&self.files) {
            Ok(entries) => entries,
            Err(error) => {
                self.outcome = Some(Err(error));
                return;
            }
        };
        cfg.languages = entries.iter().map(|(language, ..)| *language).collect();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.outcome = None;
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = tx.send(run_arena(&cfg, &entries, None, None));
            ctx.request_repaint();
        });
    }
}

impl RedforgeApp {
    pub(crate) fn render_arena_tab(&mut self, ui: &mut egui::Ui) {
        card_frame().show(ui, |ui| {
            line(ui, "CANDIDATE FILES, ONE PER LINE", 11.0, TEXT_MUTED);
            ui.add(
                egui::TextEdit::multiline(&mut self.arena.files)
                    .font(FontId::monospace(11.5))
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            let busy = self.running || self.arena.running();
            let button = egui::Button::new(
                RichText::new(if self.arena.running() {
                    "COMPARING..."
                } else {
                    "RUN ARENA"
                })
                .font(FontId::monospace(12.0))
                .color(TEXT_PRIMARY),
            )
            .fill(BLOOD_CRIMSON)
            .corner_radius(CornerRadius::same(2));
            // Two measurements at once would disturb each other.
            if ui.add_enabled(!busy, button).clicked() {
                let target = PathBuf::from(&self.target_path);
                let cfg = ArenaConfig {
                    target_name: self.target_name.clone(),
                    baseline_language: Language::from_path(&target),
                    baseline_source: target,
                    languages: Vec::new(),
                    workspace_dir: PathBuf::from(".redforge_tmp/arena"),
                    security_profile: self.security_profile,
                    max_repair_attempts: 0,
                    warmup_runs: 1,
                    bench_runs: 5,
                    bench_scale: 1,
                    timeout_ms: 15_000,
                    corpus: CorpusConfig {
                        profile: self.corpus_profile,
                        ..Default::default()
                    },
                    weights: ScoreWeights::default(),
                };
                self.arena.start(cfg, ui.ctx());
            }
        });
        ui.add_space(8.0);
        match &self.arena.outcome {
            Some(Ok(report)) => render_report(ui, report),
            Some(Err(error)) => line(ui, error, 11.5, BLOOD_CRIMSON),
            None => {}
        }
    }

    pub(crate) fn render_compilers_tab(&mut self, ui: &mut egui::Ui) {
        card_frame().show(ui, |ui| {
            for tool in installer::toolchains() {
                let (state, color) = match (tool.installed_version(&self.toolchain), tool.plan()) {
                    (Some(version), _) => (version, PASS_EMERALD),
                    (None, Ok(_)) => (
                        format!("missing: run `redforge setup {}`", tool.id),
                        WARN_AMBER,
                    ),
                    (None, Err(how)) => (format!("missing: {how}"), TEXT_MUTED),
                };
                line(
                    ui,
                    format!("{}  ({})", tool.name, tool.needed_for),
                    12.0,
                    TEXT_PRIMARY,
                );
                line(ui, state, 11.0, color);
                ui.add_space(8.0);
            }
            let (text, color) = match &sandbox_status().warning {
                Some(warning) => (warning.clone(), WARN_AMBER),
                None => (sandbox_status().label.to_string(), PASS_EMERALD),
            };
            line(ui, "Isolation for candidates", 12.0, TEXT_PRIMARY);
            line(ui, text, 11.0, color);
            ui.add_space(8.0);
            tab_btn(ui, "CHECK AGAIN", false, || {
                self.toolchain = ToolchainStatus::detect();
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use redforge_core::arena::BestByGoal;
    use redforge_core::duel::Duel;

    fn entry(id: &str, speedup: Option<(f64, f64, f64)>, verdict: Verdict) -> ArenaEntry {
        ArenaEntry {
            id: id.into(),
            language: Language::Go,
            backend: Backend::Go,
            compiler_used: "go".into(),
            safety_guarantee: "go".into(),
            strategy: "test".into(),
            gate1_passed: speedup.is_some(),
            repair_attempts: 0,
            compile_ms: 1.0,
            median_ms: speedup.map(|_| 2.0),
            p95_ms: None,
            jitter_pct: None,
            speedup: None,
            peak_rss_kb: Some(1),
            binary_bytes: Some(1),
            warning_count: 0,
            score_delta: 0.0,
            duel: speedup.map(|(low, median, high)| Duel {
                seed: 1,
                rounds: 9,
                speedup: Interval { median, low, high },
                verdict,
                compute_speedup: None,
            }),
            prompt_tokens: 0,
            completion_tokens: 0,
            repair_tokens: 0,
            speedup_per_1k_tokens: None,
            blood_profile_summary: None,
            error: speedup.is_none().then(|| "output differs".into()),
        }
    }

    /// Every text the closure paints, without a window.
    fn painted(mut draw: impl FnMut(&mut egui::Ui)) -> String {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1000.0, 3000.0),
            )),
            ..Default::default()
        };
        let output = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| draw(ui));
        });
        fn collect(shape: &egui::Shape, into: &mut String) {
            match shape {
                egui::Shape::Text(text) => {
                    into.push_str(text.galley.text());
                    into.push('\n');
                }
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| collect(s, into)),
                _ => {}
            }
        }
        let mut text = String::new();
        for clipped in &output.shapes {
            collect(&clipped.shape, &mut text);
        }
        text
    }

    #[test]
    fn files_become_entries_and_unknown_languages_are_refused() {
        let entries = parse_files("a/main.go\n\n  b/main.c  \nc/main.cpp").unwrap();
        let languages: Vec<Language> = entries.iter().map(|e| e.0).collect();
        assert_eq!(languages, [Language::Go, Language::C, Language::Cpp]);
        assert_eq!(entries[1].2, PathBuf::from("b/main.c"));
        assert!(parse_files("notes.txt").is_err());
        assert!(parse_files(" \n").is_err());
        assert!(parse_files(&ArenaState::default().files).is_ok());
    }

    #[test]
    fn the_report_shows_margins_ties_and_reasons() {
        let report = ArenaReport {
            target_name: "t".into(),
            security_profile: SecurityProfile::Strict,
            corpus_profile: "standard".into(),
            corpus_frames: 1,
            bench_scale: 1,
            baseline_language: Language::Rust,
            baseline_sha256: String::new(),
            baseline_ms: 4.0,
            baseline_rss_kb: 1,
            baseline_bytes: 1,
            toolchain: ToolchainStatus::detect(),
            entries: vec![
                entry("P1", Some((1.8, 2.0, 2.2)), Verdict::Faster),
                entry("P2", Some((0.9, 1.0, 1.1)), Verdict::Tie),
                entry("P3", None, Verdict::Tie),
            ],
            total_tokens: Default::default(),
            winner_id: Some("P1".into()),
            best_by_goal: BestByGoal::default(),
        };
        let text = painted(|ui| render_report(ui, &report));
        for expected in [
            "WINNER: P1",
            "2.00x, between 1.80x and 2.20x",
            "FASTER",
            "TIE: inside the noise",
            "output differs",
            "REJECTED",
        ] {
            assert!(text.contains(expected), "{expected} missing in {text}");
        }
        assert_eq!(chart_limit(&report.entries), 2.2);
    }

    #[test]
    fn an_arena_that_dies_is_reported() {
        let (tx, rx) = mpsc::channel();
        let mut arena = ArenaState {
            rx: Some(rx),
            ..Default::default()
        };
        arena.drain();
        assert!(arena.running());
        drop(tx);
        arena.drain();
        assert!(!arena.running());
        assert!(matches!(arena.outcome, Some(Err(_))));
    }
}
