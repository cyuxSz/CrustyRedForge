//! What installations from before the rename still use: `REDFORGE_*` variables and the old database.

use std::path::{Path, PathBuf};

const DB: &str = "koval_memory.db";
const OLD_DB: &str = "redforge_memory.db";
/// Mark that earlier versions left in the folders they may clean.
pub(crate) const WORKSPACE_MARKER: &str = ".redforge-workspace";

/// Held by an earlier version while it uses the folder.
pub(crate) const WORKSPACE_LOCK: &str = ".redforge.lock";

/// Value of `KOVAL_<name>`, else of `REDFORGE_<name>`. An empty value counts as not set.
pub fn env_var(name: &str) -> Option<String> {
    first_set(name, |key| std::env::var(key).ok())
}

fn first_set(name: &str, get: impl Fn(&str) -> Option<String>) -> Option<String> {
    ["KOVAL_", "REDFORGE_"]
        .iter()
        .find_map(|prefix| get(&format!("{prefix}{name}")).filter(|v| !v.trim().is_empty()))
}

/// Default database in the current directory: the old file while it is the only one there.
pub fn memory_db() -> PathBuf {
    memory_db_in(Path::new(""))
}

fn memory_db_in(dir: &Path) -> PathBuf {
    let (new, old) = (dir.join(DB), dir.join(OLD_DB));
    if !new.exists() && old.exists() {
        old
    } else {
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_new_name_wins_and_the_old_one_still_counts() {
        let both = |key: &str| Some(key.to_string());
        assert_eq!(first_set("MODEL", both).as_deref(), Some("KOVAL_MODEL"));
        let old = |key: &str| match key {
            "KOVAL_MODEL" => Some(String::new()),
            "REDFORGE_MODEL" => Some("m".to_string()),
            _ => None,
        };
        assert_eq!(first_set("MODEL", old).as_deref(), Some("m"));
        assert_eq!(first_set("API_KEY", old), None);
    }

    #[test]
    fn an_existing_database_keeps_being_used() {
        let dir = crate::sandbox::PrivateDir::new("koval_legacy").expect("temporary directory");
        assert!(memory_db_in(dir.path()).ends_with(DB));
        std::fs::write(dir.path().join(OLD_DB), b"").expect("old database");
        assert!(memory_db_in(dir.path()).ends_with(OLD_DB));
        std::fs::write(dir.path().join(DB), b"").expect("new database");
        assert!(memory_db_in(dir.path()).ends_with(DB));
    }
}
