#![forbid(unsafe_code)]

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedRule {
    pub id: i64,
    pub target_name: String,
    pub from_lang: String,
    pub to_lang: String,
    pub strategy: String,
    pub hypothesis: String,
    pub score_delta: f64,
    pub latency_delta_pct: f64,
    pub rss_delta_pct: f64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadEnd {
    pub id: i64,
    pub target_name: String,
    pub language: String,
    pub strategy: String,
    pub failure_reason: String,
    pub shrunk_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shrunk_counterexample_sequence_hex: Option<Vec<String>>,
    pub created_at: String,
}

pub struct EvolutionaryMemory {
    conn: Connection,
}

impl EvolutionaryMemory {
    pub(crate) fn open_read_only(path: &Path) -> Result<Self, MemoryError> {
        let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        Ok(Self { conn })
    }

    pub fn open(path: &Path) -> Result<Self, MemoryError> {
        let mut conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_name TEXT NOT NULL,
                baseline_sha256 TEXT NOT NULL,
                baseline_ms REAL NOT NULL,
                baseline_rss_kb INTEGER NOT NULL,
                baseline_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                candidate_label TEXT NOT NULL,
                language TEXT NOT NULL,
                backend TEXT NOT NULL,
                strategy TEXT NOT NULL,
                gate1_passed INTEGER NOT NULL,
                score_delta REAL NOT NULL,
                median_ms REAL,
                peak_rss_kb INTEGER,
                binary_bytes INTEGER,
                source_code TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS verified_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_name TEXT NOT NULL,
                from_lang TEXT NOT NULL,
                to_lang TEXT NOT NULL,
                strategy TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                score_delta REAL NOT NULL,
                latency_delta_pct REAL NOT NULL,
                rss_delta_pct REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dead_ends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_name TEXT NOT NULL,
                language TEXT NOT NULL,
                strategy TEXT NOT NULL,
                failure_reason TEXT NOT NULL,
                shrunk_hex TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_candidates_run_id
                ON candidates(run_id);
            CREATE INDEX IF NOT EXISTS idx_verified_rules_target_score
                ON verified_rules(target_name, score_delta DESC);
            CREATE INDEX IF NOT EXISTS idx_dead_ends_target
                ON dead_ends(target_name, id DESC);",
        )?;
        // Old rows have no evidence of a duel.
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let has_status: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('verified_rules') WHERE name = 'status')",
            [], |r| r.get(0),
        )?;
        if !has_status {
            tx.execute_batch(
                "ALTER TABLE verified_rules ADD COLUMN status TEXT NOT NULL DEFAULT 'hint';",
            )?;
        }
        let has_sequence: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('dead_ends') WHERE name = 'sequence_hex')",
            [], |r| r.get(0),
        )?;
        if !has_sequence {
            tx.execute_batch("ALTER TABLE dead_ends ADD COLUMN sequence_hex TEXT;")?;
        }
        tx.commit()?;
        Ok(Self { conn })
    }

    pub fn start_run(
        &self,
        target_name: &str,
        baseline_sha256: &str,
        baseline_ms: f64,
        baseline_rss_kb: u64,
        baseline_bytes: u64,
    ) -> Result<i64, MemoryError> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO runs (target_name, baseline_sha256, baseline_ms, baseline_rss_kb, baseline_bytes, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                target_name,
                baseline_sha256,
                baseline_ms,
                baseline_rss_kb as i64,
                baseline_bytes as i64,
                now
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_candidate(
        &self,
        run_id: i64,
        generation: u32,
        label: &str,
        language: &str,
        backend: &str,
        strategy: &str,
        gate1_passed: bool,
        score_delta: f64,
        median_ms: Option<f64>,
        peak_rss_kb: Option<u64>,
        binary_bytes: Option<u64>,
        source_code: &str,
    ) -> Result<(), MemoryError> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO candidates (run_id, generation, candidate_label, language, backend, strategy,
             gate1_passed, score_delta, median_ms, peak_rss_kb, binary_bytes, source_code, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                run_id,
                generation as i64,
                label,
                language,
                backend,
                strategy,
                if gate1_passed { 1 } else { 0 },
                score_delta,
                median_ms,
                peak_rss_kb.map(|v| v as i64),
                binary_bytes.map(|v| v as i64),
                source_code,
                now
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hint(
        &self,
        target_name: &str,
        from_lang: &str,
        to_lang: &str,
        strategy: &str,
        hypothesis: &str,
        score_delta: f64,
        latency_delta_pct: f64,
        rss_delta_pct: f64,
    ) -> Result<(), MemoryError> {
        self.record_rule(
            target_name,
            from_lang,
            to_lang,
            strategy,
            hypothesis,
            score_delta,
            latency_delta_pct,
            rss_delta_pct,
            "hint",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_verified_rule(
        &self,
        target_name: &str,
        from_lang: &str,
        to_lang: &str,
        strategy: &str,
        hypothesis: &str,
        score_delta: f64,
        latency_delta_pct: f64,
        rss_delta_pct: f64,
    ) -> Result<(), MemoryError> {
        self.record_rule(
            target_name,
            from_lang,
            to_lang,
            strategy,
            hypothesis,
            score_delta,
            latency_delta_pct,
            rss_delta_pct,
            "verified",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rule(
        &self,
        target_name: &str,
        from_lang: &str,
        to_lang: &str,
        strategy: &str,
        hypothesis: &str,
        score_delta: f64,
        latency_delta_pct: f64,
        rss_delta_pct: f64,
        status: &str,
    ) -> Result<(), MemoryError> {
        let now = chrono::Utc::now().to_rfc3339();
        let existing: Option<i64> = self.conn.query_row(
            "SELECT id FROM verified_rules WHERE target_name = ?1 AND from_lang = ?2 AND to_lang = ?3
                   AND strategy = ?4 AND hypothesis = ?5 ORDER BY status = 'verified' DESC LIMIT 1",
            params![target_name, from_lang, to_lang, strategy, hypothesis],
            |r| r.get(0),
        ).optional()?;
        if let Some(id) = existing {
            self.conn.execute(
                "UPDATE verified_rules
                 SET score_delta = ?1, latency_delta_pct = ?2, rss_delta_pct = ?3, created_at = ?4, status = ?6
                 WHERE id = ?5 AND ((status = ?6 AND score_delta < ?1) OR (status = 'hint' AND ?6 = 'verified'))",
                params![score_delta, latency_delta_pct, rss_delta_pct, now, id, status],
            )?;
            return Ok(());
        }

        self.conn.execute(
            "INSERT INTO verified_rules (target_name, from_lang, to_lang, strategy, hypothesis,
             score_delta, latency_delta_pct, rss_delta_pct, created_at, status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                target_name,
                from_lang,
                to_lang,
                strategy,
                hypothesis,
                score_delta,
                latency_delta_pct,
                rss_delta_pct,
                now,
                status
            ],
        )?;
        Ok(())
    }

    pub fn record_dead_end(
        &self,
        target_name: &str,
        language: &str,
        strategy: &str,
        failure_reason: &str,
        shrunk_hex: Option<&str>,
    ) -> Result<(), MemoryError> {
        self.record_counterexample(
            target_name,
            language,
            strategy,
            failure_reason,
            shrunk_hex,
            None,
        )
    }

    pub(crate) fn record_gate_failure(
        &self,
        target_name: &str,
        language: &str,
        strategy: &str,
        gate: &redforge_core::oracle::Gate1Result,
    ) -> Result<(), MemoryError> {
        let sequence = gate
            .shrunk_counterexample_sequence_hex
            .as_ref()
            .map(|frames| serde_json::json!(frames).to_string());
        self.record_counterexample(
            target_name,
            language,
            strategy,
            gate.failure_reason.as_deref().unwrap_or("gate1 failed"),
            gate.shrunk_counterexample_hex.as_deref(),
            sequence.as_deref(),
        )
    }

    fn record_counterexample(
        &self,
        target_name: &str,
        language: &str,
        strategy: &str,
        failure_reason: &str,
        shrunk_hex: Option<&str>,
        sequence: Option<&str>,
    ) -> Result<(), MemoryError> {
        let now = chrono::Utc::now().to_rfc3339();
        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM dead_ends
                 WHERE target_name = ?1 AND language = ?2
                   AND strategy = ?3 AND failure_reason = ?4
                 LIMIT 1",
                params![target_name, language, strategy, failure_reason],
                |r| r.get(0),
            )
            .optional()?;

        if let Some(id) = existing {
            self.conn.execute(
                "UPDATE dead_ends
                 SET shrunk_hex = CASE WHEN ?2 IS NULL THEN COALESCE(?1, shrunk_hex) END,
                     sequence_hex = CASE WHEN ?1 IS NULL THEN COALESCE(?2, sequence_hex) END,
                     created_at = ?3 WHERE id = ?4",
                params![shrunk_hex, sequence, now, id],
            )?;
            return Ok(());
        }

        self.conn.execute(
            "INSERT INTO dead_ends (target_name, language, strategy, failure_reason, shrunk_hex, created_at, sequence_hex)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![target_name, language, strategy, failure_reason, shrunk_hex, now, sequence],
        )?;
        Ok(())
    }

    pub fn top_rules(&self, limit: usize) -> Result<Vec<LearnedRule>, MemoryError> {
        // Read-only clients cannot migrate legacy hints to the status column.
        if !self
            .conn
            .prepare("SELECT * FROM verified_rules")?
            .column_names()
            .contains(&"status")
        {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT id, target_name, from_lang, to_lang, strategy, hypothesis, score_delta,
                    latency_delta_pct, rss_delta_pct, created_at
             FROM verified_rules WHERE status = 'verified' ORDER BY score_delta DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], Self::map_rule)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Prioritizes verified rules learned on `target_name` (indexed via `idx_verified_rules_target_score`),
    /// then backfills remaining slots with top portable cross-target wins.
    pub fn top_rules_for_target(
        &self,
        target_name: &str,
        limit: usize,
    ) -> Result<Vec<LearnedRule>, MemoryError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, target_name, from_lang, to_lang, strategy, hypothesis, score_delta,
                    latency_delta_pct, rss_delta_pct, created_at
             FROM verified_rules
             WHERE status = 'verified' AND target_name = ?1
             ORDER BY score_delta DESC LIMIT ?2",
        )?;
        let mut rules: Vec<LearnedRule> = stmt
            .query_map(params![target_name, limit as i64], Self::map_rule)?
            .filter_map(Result::ok)
            .collect();

        if rules.len() < limit {
            let remaining = (limit - rules.len()) as i64;
            let mut other_stmt = self.conn.prepare(
                "SELECT id, target_name, from_lang, to_lang, strategy, hypothesis, score_delta,
                        latency_delta_pct, rss_delta_pct, created_at
                 FROM verified_rules
                 WHERE status = 'verified' AND target_name != ?1
                 ORDER BY score_delta DESC LIMIT ?2",
            )?;
            let others = other_stmt
                .query_map(params![target_name, remaining], Self::map_rule)?
                .filter_map(Result::ok);
            rules.extend(others);
        }
        Ok(rules)
    }

    fn map_rule(r: &rusqlite::Row<'_>) -> rusqlite::Result<LearnedRule> {
        Ok(LearnedRule {
            id: r.get(0)?,
            target_name: r.get(1)?,
            from_lang: r.get(2)?,
            to_lang: r.get(3)?,
            strategy: r.get(4)?,
            hypothesis: r.get(5)?,
            score_delta: r.get(6)?,
            latency_delta_pct: r.get(7)?,
            rss_delta_pct: r.get(8)?,
            created_at: r.get(9)?,
        })
    }

    pub fn recent_dead_ends(&self, limit: usize) -> Result<Vec<DeadEnd>, MemoryError> {
        let query = self.conn.prepare("SELECT * FROM dead_ends")?;
        let sql = if query.column_names().contains(&"sequence_hex") {
            "SELECT id, target_name, language, strategy, failure_reason, shrunk_hex, created_at, sequence_hex
             FROM dead_ends ORDER BY created_at DESC, id DESC LIMIT ?1"
        } else {
            "SELECT id, target_name, language, strategy, failure_reason, shrunk_hex, created_at, NULL
             FROM dead_ends ORDER BY created_at DESC, id DESC LIMIT ?1"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let rows = stmt.query_map(params![limit as i64], Self::map_dead_end)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Repeated failures refresh created_at in place, including global review findings.
    pub fn recent_dead_ends_for_target(
        &self,
        target_name: &str,
        limit: usize,
    ) -> Result<Vec<DeadEnd>, MemoryError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, target_name, language, strategy, failure_reason, shrunk_hex, created_at, sequence_hex
             FROM dead_ends
             WHERE target_name IN (?1, 'global')
             ORDER BY created_at DESC, id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![target_name, limit as i64], Self::map_dead_end)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn map_dead_end(r: &rusqlite::Row<'_>) -> rusqlite::Result<DeadEnd> {
        Ok(DeadEnd {
            id: r.get(0)?,
            target_name: r.get(1)?,
            language: r.get(2)?,
            strategy: r.get(3)?,
            failure_reason: r.get(4)?,
            shrunk_hex: r.get(5)?,
            shrunk_counterexample_sequence_hex: r
                .get::<_, Option<String>>(7)?
                .map(|text| {
                    serde_json::from_str(&text).map_err(|e| {
                        rusqlite::Error::FromSqlConversionFailure(
                            7,
                            rusqlite::types::Type::Text,
                            Box::new(e),
                        )
                    })
                })
                .transpose()?,
            created_at: r.get(6)?,
        })
    }

    pub fn count_candidates(&self) -> Result<i64, MemoryError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM candidates", [], |r| r.get(0))?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_duel_evidence_can_promote_legacy_or_manual_hints() {
        let path = std::env::temp_dir().join(format!("rf_legacy_{}.db", std::process::id()));
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE verified_rules (id INTEGER PRIMARY KEY, target_name TEXT, from_lang TEXT, to_lang TEXT, strategy TEXT, hypothesis TEXT, score_delta REAL, latency_delta_pct REAL, rss_delta_pct REAL, created_at TEXT);
        INSERT INTO verified_rules VALUES (1,'test','rust','rust','scan','old',99,0,0,'old');
        CREATE TABLE dead_ends (id INTEGER PRIMARY KEY, target_name TEXT, language TEXT, strategy TEXT, failure_reason TEXT, shrunk_hex TEXT, created_at TEXT);
        INSERT INTO dead_ends VALUES (1,'test','rust','scan','failed','5a','old');").unwrap();
        drop(conn);
        for open in [EvolutionaryMemory::open_read_only, EvolutionaryMemory::open] {
            let db = open(&path).unwrap();
            let rows = db.recent_dead_ends(1).unwrap();
            assert_eq!(rows[0].shrunk_hex.as_deref(), Some("5a"));
            assert!(rows[0].shrunk_counterexample_sequence_hex.is_none());
        }
        let mem = EvolutionaryMemory::open(&path).unwrap();
        mem.record_hint("test", "rust", "rust", "scan", "new", 100., 0., 0.)
            .unwrap();
        assert!(mem.top_rules(5).unwrap().is_empty());
        for target in ["test", "other"] {
            assert!(mem.top_rules_for_target(target, 5).unwrap().is_empty());
        }
        mem.record_verified_rule("test", "rust", "rust", "scan", "old", 5., 2., 0.)
            .unwrap();
        mem.record_hint("test", "rust", "rust", "scan", "old", 200., 0., 0.)
            .unwrap();
        drop(mem);
        let rules = EvolutionaryMemory::open(&path)
            .unwrap()
            .top_rules(5)
            .unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, 1);
        assert_eq!(rules[0].score_delta, 5.);
        std::fs::remove_file(path).unwrap();
    }

    use super::*;

    #[test]
    fn sqlite_memory_roundtrip() {
        let mem = EvolutionaryMemory::open(Path::new(":memory:")).expect("open");
        let run_id = mem
            .start_run("test_kernel", "deadbeef", 12.5, 4096, 120_000)
            .expect("run");
        mem.record_candidate(
            run_id,
            1,
            "P1",
            "rust",
            "forge",
            "zero_copy",
            true,
            48.5,
            Some(5.0),
            Some(2048),
            Some(95_000),
            "fn main() {}",
        )
        .expect("cand");
        mem.record_verified_rule(
            "test_kernel",
            "rust",
            "blood",
            "zero_copy",
            "no clones",
            48.5,
            60.0,
            50.0,
        )
        .expect("rule");
        mem.record_dead_end("test_kernel", "rust", "bad_opt", "bit mismatch", Some("3d"))
            .expect("dead");

        assert_eq!(mem.count_candidates().expect("cnt"), 1);
        assert_eq!(mem.top_rules(5).expect("rules").len(), 1);
        assert_eq!(mem.recent_dead_ends(5).expect("dead").len(), 1);
    }

    #[test]
    fn dead_ends_keep_sequences_separate_from_legacy_hex() {
        let mem = EvolutionaryMemory::open(Path::new(":memory:")).unwrap();
        mem.record_dead_end("k", "rust", "s", "failed", Some("ff"))
            .unwrap();
        let gate = redforge_core::oracle::Gate1Result {
            passed: false,
            output_sha256: String::new(),
            frames_checked: 2,
            failure_reason: Some("failed".into()),
            shrunk_counterexample_hex: None,
            shrunk_counterexample_sequence_hex: Some(vec!["70".into(), "5a".into()]),
        };
        mem.record_gate_failure("k", "rust", "s", &gate).unwrap();
        let rows = mem.recent_dead_ends(1).unwrap();
        assert_eq!(rows[0].shrunk_hex, None);
        assert_eq!(
            rows[0].shrunk_counterexample_sequence_hex,
            Some(vec!["70".into(), "5a".into()])
        );
    }

    #[test]
    fn recurring_failures_outrank_newer_ids_and_include_global_reviews() {
        let mem = EvolutionaryMemory::open(Path::new(":memory:")).unwrap();
        for target in ["local", "global", "other"] {
            mem.record_dead_end(target, "rust", "scan", "failed", None)
                .unwrap();
        }
        mem.conn
            .execute(
                "UPDATE dead_ends SET created_at = '2000-01-01T00:00:00+00:00'",
                [],
            )
            .unwrap();
        mem.record_dead_end("local", "rust", "scan", "failed", None)
            .unwrap();
        assert_eq!(mem.recent_dead_ends(1).unwrap()[0].target_name, "local");
        let rows = mem.recent_dead_ends_for_target("local", 3).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].target_name, "local");
        assert_eq!(rows[1].target_name, "global");
        assert_eq!(
            mem.recent_dead_ends_for_target("global", 3).unwrap().len(),
            1
        );
    }

    #[test]
    fn dead_ends_deduplicate_and_preserve_shrunk_hex() {
        let mem = EvolutionaryMemory::open(Path::new(":memory:")).expect("open");
        mem.record_dead_end("k", "rust", "bad_opt", "bit mismatch", None)
            .expect("d1");
        mem.record_dead_end("k", "rust", "bad_opt", "bit mismatch", Some("deadbeef"))
            .expect("d2");
        mem.record_dead_end("k", "rust", "bad_opt", "bit mismatch", None)
            .expect("d3");

        let rows = mem.recent_dead_ends(10).expect("dead");
        assert_eq!(rows.len(), 1, "identical dead ends must deduplicate");
        assert_eq!(rows[0].shrunk_hex.as_deref(), Some("deadbeef"));
    }

    #[test]
    fn target_scoped_queries_isolate_dead_ends_and_prioritize_target_rules() {
        let mem = EvolutionaryMemory::open(Path::new(":memory:")).expect("open");
        mem.record_verified_rule(
            "target_b",
            "rust",
            "rust",
            "global_win",
            "h",
            90.0,
            50.0,
            0.0,
        )
        .expect("r_b");
        mem.record_verified_rule(
            "target_a",
            "rust",
            "rust",
            "local_win",
            "h",
            20.0,
            15.0,
            0.0,
        )
        .expect("r_a");
        mem.record_dead_end("target_b", "rust", "bad_b", "compile err", None)
            .expect("d_b");
        mem.record_dead_end("target_a", "rust", "bad_a", "bit mismatch", Some("0a"))
            .expect("d_a");

        let rules_a = mem.top_rules_for_target("target_a", 5).expect("rules_a");
        assert_eq!(rules_a.len(), 2);
        assert_eq!(
            rules_a[0].target_name, "target_a",
            "same-target rules must be prioritized first"
        );
        assert_eq!(rules_a[1].target_name, "target_b");

        let dead_a = mem
            .recent_dead_ends_for_target("target_a", 5)
            .expect("dead_a");
        assert_eq!(
            dead_a.len(),
            1,
            "dead_ends from other targets must not leak"
        );
        assert_eq!(dead_a[0].strategy, "bad_a");
    }
}
