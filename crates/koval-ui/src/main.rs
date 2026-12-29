#![forbid(unsafe_code)]

mod arena_tab;

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, RichText, Stroke,
};
use koval_core::compiler::{ToolchainStatus, clean_workspace};
use koval_core::contract::Language;
use koval_core::corpus::{CorpusConfig, CorpusProfile};
use koval_core::oracle::ScoreWeights;
use koval_core::sandbox::sandbox_status;
use koval_evolve::ai_client::AiConfig;
use koval_evolve::loop_engine::{
    EvaluatedCandidate, GenerationSummary, LoopConfig, LoopOutcome, LoopStatus, OutputLanguage,
    ProgressEvent, SecurityProfile, run_evolution_loop_cancellable,
};
use koval_evolve::memory::{DeadEnd, EvolutionaryMemory, LearnedRule};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;

// Palette modeled on blood-lang.org & MURMUR: pitch-black obsidian, rose hairline borders, bone typography, arterial crimson.
const BG_OBSIDIAN: Color32 = Color32::from_rgb(6, 5, 7);
const SURFACE_CARD: Color32 = Color32::from_rgb(12, 9, 12);
const BORDER_HAIRLINE: Color32 = Color32::from_rgb(58, 17, 29);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(244, 241, 242);
const TEXT_MUTED: Color32 = Color32::from_rgb(142, 136, 144);
const BLOOD_CRIMSON: Color32 = Color32::from_rgb(225, 29, 72);
const BLOOD_DEEP: Color32 = Color32::from_rgb(136, 19, 55);
const BLOOD_SPECULAR: Color32 = Color32::from_rgb(255, 240, 244);
const PASS_EMERALD: Color32 = Color32::from_rgb(34, 197, 94);
const WARN_AMBER: Color32 = Color32::from_rgb(245, 158, 11);

const BAYER4: [[f32; 4]; 4] = [
    [0.0 / 16.0, 8.0 / 16.0, 2.0 / 16.0, 10.0 / 16.0],
    [12.0 / 16.0, 4.0 / 16.0, 14.0 / 16.0, 6.0 / 16.0],
    [3.0 / 16.0, 11.0 / 16.0, 1.0 / 16.0, 9.0 / 16.0],
    [15.0 / 16.0, 7.0 / 16.0, 13.0 / 16.0, 5.0 / 16.0],
];

const DEFAULT_CHAMPION_PLACEHOLDER: &str =
    "// Run a cycle to inspect and export the verified champion source code.";

#[derive(PartialEq, Eq, Clone, Copy)]
enum ActiveTab {
    Cycle,
    Arena,
    Memory,
    ChampionCode,
    Compilers,
}

struct KovalApp {
    toolchain: ToolchainStatus,
    target_path: String,
    target_name: String,
    db_path: String,
    export_path: String,
    generations: u32,
    max_repairs: u32,
    dry_run: bool,
    persistent: bool,
    security_profile: SecurityProfile,
    output_language: OutputLanguage,
    corpus_profile: CorpusProfile,
    running: bool,
    cancel_flag: Arc<AtomicBool>,
    tab: ActiveTab,
    arena: arena_tab::ArenaState,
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

impl KovalApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_blood_theme(&cc.egui_ctx);
        let db_path = koval_core::legacy::memory_db().display().to_string();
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
            persistent: false,
            security_profile: SecurityProfile::Strict,
            output_language: OutputLanguage::Auto,
            corpus_profile: CorpusProfile::Standard,
            running: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            tab: ActiveTab::Cycle,
            arena: arena_tab::ArenaState::default(),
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
        if self.running || self.arena.running() {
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
            explore_languages: Vec::new(),
            workspace_dir: PathBuf::from(".koval_tmp"),
            memory_db: PathBuf::from(&self.db_path),
            generations: self.generations.max(1),
            beam_width: 2,
            max_repair_attempts: self.max_repairs,
            convergence_min_delta: 1.5,
            warmup_runs: 1,
            bench_runs: 5,
            bench_scale: 1,
            persistent: self.persistent,
            security_profile: self.security_profile,
            output_language: self.output_language,
            gc_keep_window: 2,
            timeout_ms: 15_000,
            corpus: CorpusConfig {
                profile: self.corpus_profile,
                ..Default::default()
            },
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
                        let tok_note = if out.token_usage.total_tokens() > 0 {
                            format!(
                                " · {} tok ({} rep)",
                                out.token_usage.total_tokens(),
                                out.token_usage.repair_tokens
                            )
                        } else {
                            String::new()
                        };
                        self.status_line = format!(
                            "COMPLETE — Champion {:+.1} pts ({}){}",
                            out.best_score,
                            out.best_language.as_str(),
                            tok_note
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

/// Why a finished search has no confirmed champion.
fn unconfirmed_message(status: LoopStatus) -> &'static str {
    match status {
        LoopStatus::Cancelled => "STOPPED BEFORE CONFIRMING A CHAMPION: the original stays",
        LoopStatus::OutputLanguageNotMet => {
            "NO VERSION IN THE REQUESTED LANGUAGE WAS CONFIRMED: the original stays"
        }
        LoopStatus::NoImprovement | LoopStatus::Completed => {
            "NO GAIN BEYOND THE NOISE: the original stays"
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

impl eframe::App for KovalApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        self.arena.drain();
        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_OBSIDIAN)
                    .inner_margin(Margin::same(22)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.set_max_width(960.0);

                    // Top bar (MURMUR x blood-lang.org header)
                    ui.horizontal(|ui| {
                        draw_option_f_emblem(ui);
                        ui.label(
                            RichText::new("KOVAL")
                                .font(FontId::new(20.0, FontFamily::Monospace))
                                .color(BLOOD_CRIMSON)
                                .strong(),
                        );
                        ui.label(
                            RichText::new(concat!(
                                "v",
                                env!("CARGO_PKG_VERSION"),
                                " · ANY LANGUAGE · P1..Pn"
                            ))
                            .font(FontId::new(11.5, FontFamily::Monospace))
                            .color(TEXT_MUTED),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            badge(ui, "GO", self.toolchain.go_available);
                            badge(ui, "RATTLE", self.toolchain.rattle_available);
                            badge(
                                ui,
                                "C/C++",
                                self.toolchain.clang_available || self.toolchain.gcc_available,
                            );
                            badge(ui, "ZIG", self.toolchain.zig_available);
                            badge(ui, "BLOOD", self.toolchain.blood_available);
                            badge(ui, "FORGE", self.toolchain.forge_available);
                            badge(ui, "CARGO", self.toolchain.cargo_available);
                        });
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Control card
                    card_frame().show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("TARGET")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.target_path)
                                    .desired_width(225.0),
                            );
                            ui.label(
                                RichText::new("GEN")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(egui::DragValue::new(&mut self.generations).range(1..=100));
                            ui.label(
                                RichText::new("FIX")
                                    .font(FontId::monospace(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(egui::DragValue::new(&mut self.max_repairs).range(0..=5));
                            ui.checkbox(&mut self.dry_run, "Dry-Run");
                            ui.checkbox(&mut self.persistent, "Persistent");
                            let is_strict = matches!(self.security_profile, SecurityProfile::Strict);
                            let sec_btn = egui::Button::new(
                                RichText::new(if is_strict {
                                    "SEC: STRICT"
                                } else {
                                    "SEC: RELAXED"
                                })
                                .font(FontId::monospace(10.5))
                                .color(if is_strict { PASS_EMERALD } else { WARN_AMBER }),
                            )
                            .fill(SURFACE_CARD)
                            .stroke(Stroke::new(
                                1.0_f32,
                                if is_strict { PASS_EMERALD } else { WARN_AMBER },
                            ))
                            .corner_radius(CornerRadius::same(2));
                            if ui.add_enabled(!self.running, sec_btn).clicked() {
                                self.security_profile = if is_strict {
                                    SecurityProfile::Relaxed
                                } else {
                                    SecurityProfile::Strict
                                };
                            }
                            let corpus_label = match self.corpus_profile {
                                CorpusProfile::Standard => "CORPUS: STD",
                                CorpusProfile::Security => "CORPUS: SEC",
                                CorpusProfile::Stress => "CORPUS: STRESS",
                            };
                            let corpus_btn = egui::Button::new(
                                RichText::new(corpus_label)
                                    .font(FontId::monospace(10.5))
                                    .color(if matches!(self.corpus_profile, CorpusProfile::Standard) {
                                        TEXT_PRIMARY
                                    } else {
                                        WARN_AMBER
                                    }),
                            )
                            .fill(SURFACE_CARD)
                            .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(2));
                            if ui.add_enabled(!self.running, corpus_btn).clicked() {
                                self.corpus_profile = match self.corpus_profile {
                                    CorpusProfile::Standard => CorpusProfile::Security,
                                    CorpusProfile::Security => CorpusProfile::Stress,
                                    CorpusProfile::Stress => CorpusProfile::Standard,
                                };
                            }
                            let out_label = match self.output_language {
                                OutputLanguage::Auto => "OUT: AUTO",
                                OutputLanguage::Rust => "OUT: RUST",
                                OutputLanguage::Blood => "OUT: BLOOD",
                                OutputLanguage::Zig => "OUT: ZIG",
                                OutputLanguage::C => "OUT: C",
                                OutputLanguage::Cpp => "OUT: C++",
                                OutputLanguage::Rattle => "OUT: RATTLE",
                                OutputLanguage::Go => "OUT: GO",
                            };
                            let out_btn = egui::Button::new(
                                RichText::new(out_label)
                                    .font(FontId::monospace(10.5))
                                    .color(TEXT_PRIMARY),
                            )
                            .fill(SURFACE_CARD)
                            .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(2));
                            if ui.add_enabled(!self.running, out_btn).clicked() {
                                self.output_language = match self.output_language {
                                    OutputLanguage::Auto => OutputLanguage::Rust,
                                    OutputLanguage::Rust => OutputLanguage::Blood,
                                    OutputLanguage::Blood => OutputLanguage::Zig,
                                    OutputLanguage::Zig => OutputLanguage::C,
                                    OutputLanguage::C => OutputLanguage::Cpp,
                                    OutputLanguage::Cpp => OutputLanguage::Rattle,
                                    OutputLanguage::Rattle => OutputLanguage::Go,
                                    OutputLanguage::Go => OutputLanguage::Auto,
                                };
                            }
                            let clean_btn = egui::Button::new(
                                RichText::new("CLEAN")
                                    .font(FontId::monospace(10.5))
                                    .color(TEXT_MUTED),
                            )
                            .fill(SURFACE_CARD)
                            .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(2));
                            if ui.add_enabled(!self.running && !self.arena.running(), clean_btn).clicked() {
                                // The arena builds in a workspace of its own inside this one.
                                let arena = clean_workspace(std::path::Path::new(".koval_tmp/arena"), true);
                                let mut rep = clean_workspace(std::path::Path::new(".koval_tmp"), true);
                                rep.reclaimed_bytes += arena.reclaimed_bytes;
                                rep.removed_dirs += arena.removed_dirs;
                                rep.removed_files += arena.removed_files;
                                let mb = (rep.reclaimed_bytes as f64) / (1024.0 * 1024.0);
                                self.status_line = format!(
                                    "CLEAN — reclaimed {:.2} MiB ({} dirs, {} files; shared cache kept).",
                                    mb, rep.removed_dirs, rep.removed_files
                                );
                            }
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
                            .corner_radius(CornerRadius::same(2));
                            if ui.add_enabled(!self.running && !self.arena.running(), btn).clicked() {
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
                                .corner_radius(CornerRadius::same(2));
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
                        tab_btn(ui, "ARENA", self.tab == ActiveTab::Arena, || {
                            self.tab = ActiveTab::Arena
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
                        tab_btn(ui, "COMPILERS", self.tab == ActiveTab::Compilers, || {
                            self.tab = ActiveTab::Compilers
                        });
                    });

                    ui.add_space(12.0);

                    egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                        ActiveTab::Cycle => self.render_cycle_tab(ui),
                        ActiveTab::Arena => self.render_arena_tab(ui),
                        ActiveTab::Memory => self.render_memory_tab(ui),
                        ActiveTab::ChampionCode => self.render_code_tab(ui),
                        ActiveTab::Compilers => self.render_compilers_tab(ui),
                    });
                });
            });
    }
}

impl KovalApp {
    fn render_cycle_tab(&mut self, ui: &mut egui::Ui) {
        if let Some(oracle_line) = &self.live_oracle_line {
            card_frame().show(ui, |ui| {
                ui.label(
                    RichText::new(oracle_line)
                        .font(FontId::monospace(11.0))
                        .color(TEXT_MUTED),
                );
                if let Some(out) = &self.outcome {
                    let confirmed = match &out.confirmation {
                        Some(duel) => format!("CHAMPION CONFIRMED ON UNSEEN INPUTS: {duel} (95%)"),
                        None => unconfirmed_message(out.status).to_string(),
                    };
                    for text in std::iter::once(&confirmed).chain(&out.discarded_finalists) {
                        ui.label(
                            RichText::new(text)
                                .font(FontId::monospace(11.0))
                                .color(TEXT_PRIMARY),
                        );
                    }
                }
                if let Some(out) = &self.outcome
                    && out.token_usage.total_tokens() > 0
                {
                    let total_calls: u64 = out
                        .token_usage
                        .per_language
                        .values()
                        .map(|s| u64::from(s.calls))
                        .sum();
                    ui.label(
                        RichText::new(format!(
                            "AI TOKENS: {} total (in={} · out={} · repair={} · calls={})",
                            out.token_usage.total_tokens(),
                            out.token_usage.prompt_tokens,
                            out.token_usage.completion_tokens,
                            out.token_usage.repair_tokens,
                            total_calls
                        ))
                        .font(FontId::monospace(10.5))
                        .color(WARN_AMBER),
                    );
                }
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
                    RichText::new("Press RUN CYCLE to establish the bit-exact SHA-256 oracle and evolve P1..Pn candidates in real time.")
                        .font(FontId::monospace(12.0))
                        .color(TEXT_MUTED),
                );
            });
            return;
        }

        let max_score = display_candidates
            .iter()
            .filter(|c| c.report.gate1.passed)
            .map(|c| c.report.score_delta)
            .fold(1.0_f64, f64::max);
        let time_sec = ui.input(|i| i.time) as f32;

        for (idx, cand) in display_candidates.iter().enumerate() {
            let ok = cand.report.gate1.passed;
            let is_champ =
                ok && (cand.report.score_delta - max_score).abs() < 1e-6 && max_score > 0.0;
            let fill_ratio = if ok {
                ((cand.report.score_delta.max(0.0) / max_score.max(1.0)) as f32).clamp(0.18, 1.0)
            } else {
                0.32
            };

            card_frame().show(ui, |ui| {
                // Header row: ID, language/backend, safety guarantee, status, score
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&cand.proposal.id)
                            .font(FontId::monospace(15.0))
                            .strong()
                            .color(if is_champ {
                                BLOOD_SPECULAR
                            } else {
                                TEXT_PRIMARY
                            }),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · [{}]",
                            cand.proposal.language.as_str().to_uppercase(),
                            cand.compiler_used,
                            cand.safety_guarantee
                        ))
                        .font(FontId::monospace(10.5))
                        .color(TEXT_MUTED),
                    );
                    if cand.repair_attempts > 0 {
                        ui.label(
                            RichText::new(format!("FIXED ×{}", cand.repair_attempts))
                                .font(FontId::monospace(10.0))
                                .color(WARN_AMBER),
                        );
                    }
                    if let Some(t) = &cand.report.telemetry
                        && t.warning_count > 0
                    {
                        ui.label(
                            RichText::new(format!("WARN ×{}", t.warning_count))
                                .font(FontId::monospace(10.0))
                                .color(WARN_AMBER),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let score_color = if is_champ {
                            BLOOD_SPECULAR
                        } else if ok && cand.report.score_delta > 0.0 {
                            PASS_EMERALD
                        } else {
                            BLOOD_CRIMSON
                        };
                        ui.label(
                            RichText::new(format!("{:+.1} pts", cand.report.score_delta))
                                .font(FontId::monospace(15.0))
                                .strong()
                                .color(score_color),
                        );
                        ui.label(
                            RichText::new(if is_champ {
                                "CHAMPION · BIT-EXACT ✓"
                            } else if ok {
                                "BIT-EXACT ✓"
                            } else {
                                "SHRUNK / REJECTED ✗"
                            })
                            .font(FontId::monospace(10.5))
                            .color(score_color),
                        );
                    });
                });

                ui.add_space(4.0);
                // Bayer-dithered glossy liquid-blood beam line (0 textures, 0 heap allocs)
                draw_bayer_blood_beam(ui, fill_ratio, ok, is_champ, time_sec, idx as f32 * 1.3);
                ui.add_space(4.0);

                if let Some(t) = &cand.report.telemetry {
                    let mut meta = format!(
                        "median {:.3} ms (p95 {:.3} ms)  |  {} KB RSS  |  {} B",
                        t.median_ms, t.p95_ms, t.hw.peak_rss_kb, t.binary_bytes
                    );
                    if let Some(ipc) = t.hw.ipc() {
                        meta.push_str(&format!("  |  IPC {ipc:.2}"));
                    }
                    if let Some(cm) = t.hw.cache_misses {
                        meta.push_str(&format!("  |  cache_misses {cm}"));
                    }
                    if let Some(bm) = t.hw.branch_misses {
                        meta.push_str(&format!("  |  branch_misses {bm}"));
                    }
                    ui.label(
                        RichText::new(meta)
                            .font(FontId::monospace(10.5))
                            .color(TEXT_MUTED),
                    );
                    if let Some(rss_w) = &t.rss_regression_warning {
                        ui.label(
                            RichText::new(format!("[ANTI-DOS] {rss_w}"))
                                .font(FontId::monospace(10.0))
                                .color(BLOOD_CRIMSON),
                        );
                    }
                    if let Some(bp) = &t.hw.blood_profile_summary {
                        ui.label(
                            RichText::new(format!("blood_profile: {bp}"))
                                .font(FontId::monospace(10.0))
                                .color(WARN_AMBER),
                        );
                    }
                }

                ui.label(
                    RichText::new(format!(
                        "{} — {}",
                        cand.proposal.strategy, cand.proposal.hypothesis
                    ))
                    .font(FontId::monospace(10.5))
                    .color(TEXT_PRIMARY),
                );
                if let Some(hex) = &cand.report.gate1.shrunk_counterexample_hex {
                    ui.label(
                        RichText::new(format!("shrunk_hex: {hex}"))
                            .font(FontId::monospace(10.0))
                            .color(BLOOD_CRIMSON),
                    );
                }
            });
            ui.add_space(6.0);
        }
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

fn draw_option_f_emblem(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(20.0, 24.0), egui::Sense::hover());
    let p = ui.painter();
    let cx = rect.center().x;
    let top = rect.top() + 1.0;
    let bot = rect.bottom() - 1.0;
    let mid_y = rect.center().y + 3.0;
    // Crisp geometric blood drop silhouette
    let drop_pts = vec![
        egui::pos2(cx, top),
        egui::pos2(rect.right() - 2.0, mid_y),
        egui::pos2(rect.right() - 4.0, bot - 2.0),
        egui::pos2(cx, bot),
        egui::pos2(rect.left() + 4.0, bot - 2.0),
        egui::pos2(rect.left() + 2.0, mid_y),
    ];
    p.add(egui::Shape::convex_polygon(
        drop_pts,
        BLOOD_CRIMSON,
        Stroke::NONE,
    ));
    // Glossy upper-left specular pixel streak
    p.line_segment(
        [
            egui::pos2(cx - 4.5, mid_y - 3.5),
            egui::pos2(cx - 2.5, top + 6.0),
        ],
        Stroke::new(1.5_f32, BLOOD_SPECULAR),
    );
    // Negative-space brutalist anvil bar inside drop
    p.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(cx - 5.0, mid_y + 1.0),
            egui::pos2(cx + 5.0, mid_y + 4.0),
        ),
        CornerRadius::ZERO,
        BG_OBSIDIAN,
    );
    // Negative-space hammer strike
    p.line_segment(
        [
            egui::pos2(cx - 1.0, mid_y - 2.0),
            egui::pos2(cx + 4.5, mid_y - 5.5),
        ],
        Stroke::new(1.8_f32, BG_OBSIDIAN),
    );
}

fn draw_bayer_blood_beam(
    ui: &mut egui::Ui,
    fill_ratio: f32,
    passed: bool,
    is_champion: bool,
    time_sec: f32,
    phase: f32,
) {
    let width = ui.available_width().max(120.0);
    let height = 18.0_f32;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let p = ui.painter();

    // Pitch-black channel background
    p.rect_filled(rect, CornerRadius::ZERO, BG_OBSIDIAN);

    let finish_x = rect.right() - 12.0;
    let track_w = (finish_x - rect.left()).max(20.0);
    let tip_x = rect.left() + track_w * fill_ratio.clamp(0.05, 1.0);
    let cy = rect.center().y;

    // 1px baseline hairline
    p.line_segment(
        [egui::pos2(rect.left(), cy), egui::pos2(finish_x, cy)],
        Stroke::new(1.0_f32, Color32::from_rgb(36, 18, 24)),
    );

    // 4x4 Bayer ordered-dithered glossy liquid-blood pixel cells (3px crisp grid, 0 textures)
    let cell = 3.0_f32;
    let cols = ((tip_x - rect.left()) / cell).ceil() as usize;
    let rows = (height / cell).floor() as usize;
    let half_h = (height * 0.42).max(3.0);

    for cx_i in 0..cols {
        let x = rect.left() + cx_i as f32 * cell;
        if x >= tip_x {
            break;
        }
        let u = ((x - rect.left()) / track_w).clamp(0.0, 1.0);
        let wave = (u * 12.0 - time_sec * 4.5 + phase).sin() * 1.4;
        let local_h = half_h * (0.45 + 0.55 * u.sqrt());

        for cy_i in 0..rows {
            let y = rect.top() + cy_i as f32 * cell;
            let dy = (y + cell * 0.5) - (cy + wave * 0.45);
            if dy.abs() > local_h {
                continue;
            }
            let ny = dy / local_h; // -1..1
            let nz = (1.0 - ny * ny).max(0.05).sqrt();
            let diff = (-ny * 0.6 + nz * 0.75).max(0.0) * (0.35 + 0.65 * u);
            let spec = if (-0.72..=-0.15).contains(&ny) && u > 0.2 {
                nz.powi(3) * if is_champion { 0.85 } else { 0.45 }
            } else {
                0.0
            };
            let intensity = if passed {
                (0.18 + diff * 0.82).min(1.0)
            } else {
                (diff * 0.52).min(0.65)
            };
            let th = BAYER4[cy_i & 3][cx_i & 3];

            let color = if spec > 0.48 && spec > th * 0.85 {
                BLOOD_SPECULAR
            } else if intensity > th {
                if intensity - th > 0.28 {
                    BLOOD_CRIMSON
                } else {
                    BLOOD_DEEP
                }
            } else {
                continue;
            };

            p.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(cell, cell)),
                CornerRadius::ZERO,
                color,
            );
        }
    }

    // Vertical 1px crimson oracle finish line
    p.line_segment(
        [
            egui::pos2(finish_x, rect.top()),
            egui::pos2(finish_x, rect.bottom()),
        ],
        Stroke::new(1.0_f32, BLOOD_CRIMSON),
    );

    // Champion star flare or rejected crimson X-spark
    if is_champion {
        let r = 6.0_f32;
        p.line_segment(
            [egui::pos2(tip_x - r, cy), egui::pos2(tip_x + r, cy)],
            Stroke::new(1.5_f32, BLOOD_SPECULAR),
        );
        p.line_segment(
            [egui::pos2(tip_x, cy - r), egui::pos2(tip_x, cy + r)],
            Stroke::new(1.5_f32, BLOOD_SPECULAR),
        );
    } else if !passed {
        let r = 4.0_f32;
        p.line_segment(
            [egui::pos2(tip_x - r, cy - r), egui::pos2(tip_x + r, cy + r)],
            Stroke::new(1.5_f32, BLOOD_CRIMSON),
        );
        p.line_segment(
            [egui::pos2(tip_x + r, cy - r), egui::pos2(tip_x - r, cy + r)],
            Stroke::new(1.5_f32, BLOOD_CRIMSON),
        );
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
    .corner_radius(CornerRadius::same(2));
    if ui.add(btn).clicked() {
        on_click();
    }
}

fn card_frame() -> Frame {
    Frame::new()
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(12))
}

fn badge(ui: &mut egui::Ui, label: &str, ok: bool) {
    let color = if ok { PASS_EMERALD } else { TEXT_MUTED };
    Frame::new()
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0_f32, color))
        .corner_radius(CornerRadius::same(2))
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
            .with_inner_size([1000.0, 700.0])
            .with_min_inner_size([720.0, 500.0])
            .with_title(concat!("KOVAL v", env!("CARGO_PKG_VERSION"))),
        ..Default::default()
    };
    eframe::run_native(
        "KOVAL",
        options,
        Box::new(|cc| Ok(Box::new(KovalApp::new(cc)))),
    )
}
