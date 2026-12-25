#![forbid(unsafe_code)]

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, RichText, Stroke,
};
use redforge_core::ai_client::AiConfig;
use redforge_core::compiler::ToolchainStatus;
use redforge_core::contract::Language;
use redforge_core::corpus::CorpusConfig;
use redforge_core::loop_engine::{
    EvaluatedCandidate, GenerationSummary, LoopConfig, LoopOutcome, ProgressEvent,
    run_evolution_loop_cancellable,
};
use redforge_core::memory::{DeadEnd, EvolutionaryMemory, LearnedRule};
use redforge_core::oracle::ScoreWeights;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;

// Palette modeled on blood-lang.org: obsidian canvas, 1px hairline borders, bone typography, crimson accent.
const BG_OBSIDIAN: Color32 = Color32::from_rgb(10, 10, 12);
const SURFACE_CARD: Color32 = Color32::from_rgb(17, 17, 20);
const BORDER_HAIRLINE: Color32 = Color32::from_rgb(38, 38, 44);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(237, 237, 239);
const TEXT_MUTED: Color32 = Color32::from_rgb(138, 138, 148);
const BLOOD_CRIMSON: Color32 = Color32::from_rgb(220, 38, 38);
const PASS_EMERALD: Color32 = Color32::from_rgb(34, 197, 94);
const WARN_AMBER: Color32 = Color32::from_rgb(245, 158, 11);

const DEFAULT_CHAMPION_PLACEHOLDER: &str =
    "// Run a cycle to inspect and export the verified champion source code.";

#[derive(PartialEq, Eq, Clone, Copy)]
enum ActiveTab {
    Cycle,
    Memory,
    ChampionCode,
}

struct RedforgeApp {
    toolchain: ToolchainStatus,
    target_path: String,
    target_name: String,
    db_path: String,
    export_path: String,
    generations: u32,
    max_repairs: u32,
    dry_run: bool,
    running: bool,
    cancel_flag: Arc<AtomicBool>,
    tab: ActiveTab,
    rx: Option<Receiver<ProgressEvent>>,
    status_line: String,
    live_oracle_line: Option<String>,
    live_candidates: Vec<EvaluatedCandidate>,
    completed_generations: Vec<GenerationSummary>,
    selected_generation: Option<usize>,
    outcome: Option<LoopOutcome>,
    cached_champion_code: String,
    last_error: Option<String>,
    export_notice: Option<String>,
    rules: Vec<LearnedRule>,
    dead_ends: Vec<DeadEnd>,
}

impl RedforgeApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_blood_theme(&cc.egui_ctx);
        let db_path = "redforge_memory.db".to_string();
        let (rules, dead_ends) = load_memory(&db_path);

        Self {
            toolchain: ToolchainStatus::detect(),
            target_path: "examples/kernels/rust_baseline/src/main.rs".into(),
            target_name: "kv_hash_kernel".into(),
            db_path,
            export_path: "exported_champion.rs".into(),
            generations: 2,
            max_repairs: 2,
            dry_run: true,
            running: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            tab: ActiveTab::Cycle,
            rx: None,
            status_line: "IDLE — ready to establish bit-exact SHA-256 oracle.".into(),
            live_oracle_line: None,
            live_candidates: Vec::new(),
            completed_generations: Vec::new(),
            selected_generation: None,
            outcome: None,
            cached_champion_code: DEFAULT_CHAMPION_PLACEHOLDER.into(),
            last_error: None,
            export_notice: None,
            rules,
            dead_ends,
        }
    }

    fn trigger_run(&mut self, ctx: &egui::Context) {
        if self.running {
            return;
        }
        self.running = true;
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.last_error = None;
        self.export_notice = None;
        self.live_candidates.clear();
        self.completed_generations.clear();
        self.selected_generation = None;
        self.live_oracle_line = None;
        self.status_line = "Compiling baseline & generating deterministic fuzz corpus...".into();

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);

        let path = PathBuf::from(&self.target_path);
        let cfg = LoopConfig {
            target_name: self.target_name.clone(),
            baseline_language: Language::from_path(&path),
            baseline_source: path,
            workspace_dir: PathBuf::from(".redforge_tmp"),
            memory_db: PathBuf::from(&self.db_path),
            generations: self.generations.max(1),
            beam_width: 2,
            max_repair_attempts: self.max_repairs,
            convergence_min_delta: 1.5,
            warmup_runs: 1,
            bench_runs: 5,
            bench_scale: 1,
            timeout_ms: 15_000,
            corpus: CorpusConfig::default(),
            weights: ScoreWeights::default(),
        };
        let ai_cfg = AiConfig::from_env(self.dry_run, None);
        let cancel_clone = Arc::clone(&self.cancel_flag);
        let repaint_ctx = ctx.clone();

        thread::spawn(move || {
            let tx_events = tx.clone();
            let ev_ctx = repaint_ctx.clone();
            if let Err(err) =
                run_evolution_loop_cancellable(&cfg, &ai_cfg, cancel_clone, move |ev| {
                    let _ = tx_events.send(ev);
                    ev_ctx.request_repaint();
                })
            {
                let _ = tx.send(ProgressEvent::Failed(err));
                repaint_ctx.request_repaint();
            }
        });
    }

    fn request_cancel(&mut self) {
        if self.running {
            self.cancel_flag.store(true, Ordering::Relaxed);
            self.status_line = "Cancelling after current step...".into();
        }
    }

    fn drain_events(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ProgressEvent::BaselineEstablished {
                        sha256,
                        median_ms,
                        binary_bytes,
                        hw_digest,
                        ..
                    } => {
                        self.live_oracle_line = Some(format!(
                            "ORACLE SHA-256: {}  |  BASE: {:.3} ms  |  BIN: {} B  |  {}",
                            &sha256[..12],
                            median_ms,
                            binary_bytes,
                            hw_digest
                        ));
                        self.status_line = "Oracle locked. Starting evolutionary cycle...".into();
                    }
                    ProgressEvent::GenerationStarted {
                        generation,
                        total_generations,
                    } => {
                        self.live_candidates.clear();
                        self.selected_generation = None;
                        self.status_line = format!(
                            "Generation {generation}/{total_generations}: compiling P1..Pn in parallel..."
                        );
                    }
                    ProgressEvent::CandidateCompiled {
                        id,
                        compiler_used,
                        compile_ms,
                        ..
                    } => {
                        self.status_line = format!(
                            "{id} compiled via {compiler_used} in {compile_ms:.0} ms — running Gate 1..."
                        );
                    }
                    ProgressEvent::CandidateRepairing {
                        id,
                        attempt,
                        reason,
                        ..
                    } => {
                        self.status_line =
                            format!("Self-healing repair #{attempt} for {id}: {reason}");
                    }
                    ProgressEvent::CandidateEvaluated { candidate, .. } => {
                        self.status_line = format!(
                            "{} evaluated: {:+.1} pts",
                            candidate.proposal.id, candidate.report.score_delta
                        );
                        self.live_candidates.push(candidate);
                    }
                    ProgressEvent::GenerationFinished { summary } => {
                        self.status_line = format!(
                            "Generation {} complete (winner: {:?}, {:+.1} pts)",
                            summary.generation, summary.winner_id, summary.winner_score
                        );
                        self.completed_generations.push(summary);
                    }
                    ProgressEvent::Completed(out) => {
                        self.export_path =
                            format!("exported_champion.{}", out.best_language.extension());
                        self.status_line = format!(
                            "COMPLETE — Champion {:+.1} pts ({})",
                            out.best_score,
                            out.best_language.as_str()
                        );
                        self.cached_champion_code = out
                            .best_source_code
                            .clone()
                            .unwrap_or_else(|| DEFAULT_CHAMPION_PLACEHOLDER.into());
                        if !out.generations.is_empty() {
                            self.selected_generation = Some(out.generations.len() - 1);
                        }
                        self.outcome = Some(out);
                        let (r, d) = load_memory(&self.db_path);
                        self.rules = r;
                        self.dead_ends = d;
                        finished = true;
                    }
                    ProgressEvent::Failed(err) => {
                        self.last_error = Some(err);
                        self.status_line = "STOPPED / FAILED — inspect message above.".into();
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.running = false;
            self.rx = None;
        }
    }
}

fn load_memory(db_path: &str) -> (Vec<LearnedRule>, Vec<DeadEnd>) {
    match EvolutionaryMemory::open(std::path::Path::new(db_path)) {
        Ok(m) => (
            m.top_rules(12).unwrap_or_default(),
            m.recent_dead_ends(12).unwrap_or_default(),
        ),
        Err(_) => (Vec::new(), Vec::new()),
    }
}

fn apply_blood_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_OBSIDIAN;
    visuals.window_fill = SURFACE_CARD;
    visuals.widgets.noninteractive.bg_fill = SURFACE_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_HAIRLINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(24, 24, 28);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_HAIRLINE);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BLOOD_CRIMSON);
    visuals.selection.bg_fill = BLOOD_CRIMSON;
    ctx.set_visuals(visuals);
}

impl eframe::App for RedforgeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_OBSIDIAN)
                    .inner_margin(Margin::same(24)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.set_max_width(880.0);

                    // Top bar
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("REDFORGE")
                                .font(FontId::new(20.0, FontFamily::Monospace))
                                .color(TEXT_PRIMARY)
                                .strong(),
                        );
                        ui.label(
                            RichText::new("v1.0.2 · RUST ⇄ BLOOD")
                                .font(FontId::new(12.5, FontFamily::Monospace))
                                .color(BLOOD_CRIMSON),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            badge(ui, "BLOOD", self.toolchain.blood_available);
                            badge(ui, "FORGE", self.toolchain.forge_available);
                            badge(ui, "PERF", self.toolchain.perf_available);
                            badge(ui, "CARGO", self.toolchain.cargo_available);
                        });
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Control card
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("TARGET")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.target_path)
                                    .desired_width(320.0),
                            );
                            ui.label(
                                RichText::new("GEN")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(egui::DragValue::new(&mut self.generations).range(1..=10));
                            ui.label(
                                RichText::new("FIX")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(egui::DragValue::new(&mut self.max_repairs).range(0..=4));
                            ui.checkbox(&mut self.dry_run, "Dry-Run");
                            let btn = egui::Button::new(
                                RichText::new(if self.running {
                                    "EVOLVING..."
                                } else {
                                    "RUN CYCLE"
                                })
                                .font(FontId::monospace(12.0))
                                .color(TEXT_PRIMARY),
                            )
                            .fill(BLOOD_CRIMSON)
                            .corner_radius(CornerRadius::same(4));
                            if ui.add_enabled(!self.running, btn).clicked() {
                                self.trigger_run(ctx);
                            }
                            if self.running {
                                let stop_btn = egui::Button::new(
                                    RichText::new("STOP")
                                        .font(FontId::monospace(11.5))
                                        .color(TEXT_PRIMARY),
                                )
                                .fill(SURFACE_CARD)
                                .stroke(Stroke::new(1.0_f32, WARN_AMBER))
                                .corner_radius(CornerRadius::same(4));
                                if ui.add(stop_btn).clicked() {
                                    self.request_cancel();
                                }
                            }
                        });
                        ui.add_space(6.0);
                        let status_color = if self.running { WARN_AMBER } else { TEXT_MUTED };
                        ui.label(
                            RichText::new(format!("> {}", self.status_line))
                                .font(FontId::monospace(11.0))
                                .color(status_color),
                        );
                    });

                    if let Some(err) = &self.last_error {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(err)
                                .color(BLOOD_CRIMSON)
                                .font(FontId::monospace(11.5)),
                        );
                    }

                    ui.add_space(12.0);

                    // Minimal tabs
                    ui.horizontal(|ui| {
                        tab_btn(ui, "CYCLE STAGE", self.tab == ActiveTab::Cycle, || {
                            self.tab = ActiveTab::Cycle
                        });
                        tab_btn(
                            ui,
                            &format!("MEMORY ({})", self.rules.len()),
                            self.tab == ActiveTab::Memory,
                            || self.tab = ActiveTab::Memory,
                        );
                        tab_btn(
                            ui,
                            "CHAMPION CODE",
                            self.tab == ActiveTab::ChampionCode,
                            || self.tab = ActiveTab::ChampionCode,
                        );
                    });

                    ui.add_space(12.0);

                    egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                        ActiveTab::Cycle => self.render_cycle_tab(ui),
                        ActiveTab::Memory => self.render_memory_tab(ui),
                        ActiveTab::ChampionCode => self.render_code_tab(ui),
                    });
                });
            });
    }
}

impl RedforgeApp {
    fn render_cycle_tab(&mut self, ui: &mut egui::Ui) {
        if let Some(oracle_line) = &self.live_oracle_line {
            card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new(oracle_line)
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                );
            });
            ui.add_space(10.0);
        }

        // Generation selector bar (when at least 1 generation has completed)
        let gens_count = self
            .outcome
            .as_ref()
            .map(|o| o.generations.len())
            .unwrap_or(self.completed_generations.len());
        if gens_count > 0 {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("GENERATION")
                        .font(FontId::monospace(10.5))
                        .color(TEXT_MUTED),
                );
                if self.running {
                    tab_btn(ui, "LIVE", self.selected_generation.is_none(), || {
                        self.selected_generation = None;
                    });
                }
                for idx in 0..gens_count {
                    let active = self.selected_generation == Some(idx);
                    tab_btn(ui, &format!("G{}", idx + 1), active, || {
                        self.selected_generation = Some(idx);
                    });
                }
            });
            ui.add_space(8.0);
        }

        let display_candidates: &[EvaluatedCandidate] = match self.selected_generation {
            Some(idx) => {
                if let Some(gen_summary) =
                    self.outcome.as_ref().and_then(|o| o.generations.get(idx))
                {
                    &gen_summary.candidates
                } else if let Some(gen_summary) = self.completed_generations.get(idx) {
                    &gen_summary.candidates
                } else {
                    &self.live_candidates
                }
            }
            None => {
                if !self.live_candidates.is_empty() {
                    &self.live_candidates
                } else if let Some(last_gen) =
                    self.outcome.as_ref().and_then(|o| o.generations.last())
                {
                    &last_gen.candidates
                } else {
                    &[]
                }
            }
        };

        if display_candidates.is_empty() {
            card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new("Press RUN CYCLE to establish the bit-exact SHA-256 oracle and evolve P1 / P2 candidates in real time.")
                        .font(FontId::monospace(12.0))
                        .color(TEXT_MUTED),
                );
            });
            return;
        }

        ui.columns(display_candidates.len().max(1), |cols| {
            for (idx, cand) in display_candidates.iter().enumerate() {
                card_frame().show(&mut cols[idx], |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&cand.proposal.id)
                                .font(FontId::monospace(16.0))
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{} · {}",
                                cand.proposal.language.as_str().to_uppercase(),
                                cand.compiler_used
                            ))
                            .font(FontId::monospace(11.0))
                            .color(TEXT_MUTED),
                        );
                        if cand.repair_attempts > 0 {
                            ui.label(
                                RichText::new(format!("FIXED ×{}", cand.repair_attempts))
                                    .font(FontId::monospace(10.0))
                                    .color(WARN_AMBER),
                            );
                        }
                    });
                    let ok = cand.report.gate1.passed;
                    let score_color = if ok && cand.report.score_delta > 0.0 {
                        PASS_EMERALD
                    } else {
                        BLOOD_CRIMSON
                    };
                    ui.label(
                        RichText::new(format!("{:+.1}", cand.report.score_delta))
                            .font(FontId::monospace(30.0))
                            .strong()
                            .color(score_color),
                    );
                    ui.label(
                        RichText::new(if ok {
                            "GATE 1: BIT-EXACT ✓"
                        } else {
                            "GATE 1: REJECTED ✗"
                        })
                        .font(FontId::monospace(11.0))
                        .color(score_color),
                    );
                    if let Some(t) = &cand.report.telemetry {
                        ui.label(
                            RichText::new(format!(
                                "median {:.3} ms (p95 {:.3} ms)  |  {} KB RSS  |  {} B",
                                t.median_ms, t.p95_ms, t.hw.peak_rss_kb, t.binary_bytes
                            ))
                            .font(FontId::monospace(10.5))
                            .color(TEXT_MUTED),
                        );

                        // Hardware counters & Blood profile details
                        let mut hw_parts = Vec::new();
                        if let Some(ipc) = t.hw.ipc() {
                            hw_parts.push(format!("IPC {ipc:.2}"));
                        }
                        if let Some(cm) = t.hw.cache_misses {
                            hw_parts.push(format!("cache_misses {cm}"));
                        }
                        if let Some(bm) = t.hw.branch_misses {
                            hw_parts.push(format!("branch_misses {bm}"));
                        }
                        if !hw_parts.is_empty() {
                            ui.label(
                                RichText::new(hw_parts.join("  |  "))
                                    .font(FontId::monospace(10.0))
                                    .color(WARN_AMBER),
                            );
                        }
                        if let Some(bp) = &t.hw.blood_profile_summary {
                            ui.label(
                                RichText::new(format!("blood_profile: {bp}"))
                                    .font(FontId::monospace(10.0))
                                    .color(TEXT_MUTED),
                            );
                        }
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&cand.proposal.strategy)
                            .font(FontId::monospace(11.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(&cand.proposal.hypothesis)
                            .font(FontId::proportional(11.5))
                            .color(TEXT_MUTED),
                    );
                    if let Some(hex) = &cand.report.gate1.shrunk_counterexample_hex {
                        ui.label(
                            RichText::new(format!("shrunk_hex: {hex}"))
                                .font(FontId::monospace(10.0))
                                .color(BLOOD_CRIMSON),
                        );
                    }
                });
            }
        });
    }

    fn render_memory_tab(&self, ui: &mut egui::Ui) {
        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("VERIFIED RULES")
                    .font(FontId::monospace(11.0))
                    .color(PASS_EMERALD),
            );
            ui.add_space(6.0);
            if self.rules.is_empty() {
                ui.label(
                    RichText::new("No verified rules yet.")
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                );
            } else {
                for r in &self.rules {
                    ui.label(
                        RichText::new(format!(
                            "[{:+.1}] {} ({} -> {}) · {} | lat {:+.1}%, rss {:+.1}%",
                            r.score_delta,
                            r.target_name,
                            r.from_lang,
                            r.to_lang,
                            r.strategy,
                            r.latency_delta_pct,
                            r.rss_delta_pct
                        ))
                        .font(FontId::monospace(11.0))
                        .color(TEXT_PRIMARY),
                    );
                }
            }
        });

        ui.add_space(10.0);

        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("DEAD ENDS (AVOIDED)")
                    .font(FontId::monospace(11.0))
                    .color(BLOOD_CRIMSON),
            );
            ui.add_space(6.0);
            if self.dead_ends.is_empty() {
                ui.label(
                    RichText::new("No dead ends recorded.")
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                );
            } else {
                for d in &self.dead_ends {
                    ui.label(
                        RichText::new(format!(
                            "[FAIL] {} ({}) {} -> {}",
                            d.target_name, d.language, d.strategy, d.failure_reason
                        ))
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                    );
                }
            }
        });
    }

    fn render_code_tab(&mut self, ui: &mut egui::Ui) {
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("EXPORT PATH")
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                );
                ui.add(egui::TextEdit::singleline(&mut self.export_path).desired_width(300.0));
                let has_code = self
                    .outcome
                    .as_ref()
                    .and_then(|o| o.best_source_code.as_ref())
                    .is_some();
                let btn = egui::Button::new(
                    RichText::new("EXPORT CHAMPION")
                        .font(FontId::monospace(11.0))
                        .color(TEXT_PRIMARY),
                )
                .fill(BLOOD_CRIMSON)
                .corner_radius(CornerRadius::same(4));
                if ui.add_enabled(has_code, btn).clicked()
                    && let Some(code) = self
                        .outcome
                        .as_ref()
                        .and_then(|o| o.best_source_code.as_deref())
                {
                    match std::fs::write(&self.export_path, code) {
                        Ok(()) => {
                            self.export_notice =
                                Some(format!("Saved champion to {}", self.export_path));
                        }
                        Err(e) => {
                            self.export_notice = Some(format!("Export failed: {e}"));
                        }
                    }
                }
            });
            if let Some(notice) = &self.export_notice {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(notice)
                        .font(FontId::monospace(11.0))
                        .color(PASS_EMERALD),
                );
            }
            ui.add_space(8.0);
            // Zero per-frame String clone: binds directly to cached_champion_code in app state
            ui.add(
                egui::TextEdit::multiline(&mut self.cached_champion_code)
                    .font(FontId::monospace(11.5))
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        });
    }
}

fn tab_btn(ui: &mut egui::Ui, label: &str, active: bool, mut on_click: impl FnMut()) {
    let stroke = if active {
        BLOOD_CRIMSON
    } else {
        BORDER_HAIRLINE
    };
    let text_color = if active { TEXT_PRIMARY } else { TEXT_MUTED };
    let btn = egui::Button::new(
        RichText::new(label)
            .font(FontId::monospace(11.0))
            .color(text_color),
    )
    .fill(SURFACE_CARD)
    .stroke(Stroke::new(1.0_f32, stroke))
    .corner_radius(CornerRadius::same(4));
    if ui.add(btn).clicked() {
        on_click();
    }
}

fn card_frame() -> Frame {
    Frame::new()
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(14))
}

fn badge(ui: &mut egui::Ui, label: &str, ok: bool) {
    let color = if ok { PASS_EMERALD } else { TEXT_MUTED };
    Frame::new()
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0_f32, color))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(label)
                    .font(FontId::monospace(10.0))
                    .color(color),
            );
        });
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([980.0, 680.0])
            .with_min_inner_size([720.0, 500.0])
            .with_title("REDFORGE v1.0.2 — Rust ⇄ Blood"),
        ..Default::default()
    };
    eframe::run_native(
        "REDFORGE",
        options,
        Box::new(|cc| Ok(Box::new(RedforgeApp::new(cc)))),
    )
}
