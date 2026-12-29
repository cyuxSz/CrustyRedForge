#![forbid(unsafe_code)]

//! What each language needs on the machine, and how to get it from its official source.
//!
//! Nothing here downloads on its own: callers show the [`Plan`] and call [`install`] only after
//! whoever is using the program agreed.

use crate::compiler::{ToolchainStatus, strip_secret_env_vars};
use crate::oracle::sha256_hex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// How a toolchain gets onto the machine.
#[derive(Debug, Clone, Copy)]
pub enum Method {
    /// An official archive that unpacks into `~/.local/<dir>` and is linked from `~/.local/bin`.
    Archive {
        url: &'static str,
        sha256: &'static str,
        unpacks_to: &'static str,
        dir: &'static str,
        bin: &'static str,
    },
    /// The official installer at a pinned commit or tag. It verifies the release it downloads.
    Script {
        url: &'static str,
        sha256: &'static str,
        version: &'static str,
        bin_dir: &'static str,
    },
    /// The system or the vendor installs it; the text says how.
    Manual(&'static str),
}

/// A compiler the forge can use.
#[derive(Debug, Clone, Copy)]
pub struct Toolchain {
    pub id: &'static str,
    pub name: &'static str,
    pub needed_for: &'static str,
    pub method: Method,
}

const TOOLCHAINS: &[Toolchain] = &[
    Toolchain {
        id: "rust",
        name: "Rust (cargo)",
        needed_for: "rust",
        method: Method::Manual("https://rustup.rs"),
    },
    Toolchain {
        id: "forge",
        name: "Forge 0.2.4",
        needed_for: "rust with the forge backend (optional)",
        method: Method::Script {
            url: "https://raw.githubusercontent.com/0xtlt/forge/8df6d5b6ec4eaeced5cf2ca24384caf62c3503e9/install.sh",
            sha256: "ef28e83b0b54f4e4cd25bfa7afcfd5cd467fcfacb138a48d656b75f75a01a07c",
            version: "v0.2.4",
            bin_dir: ".forge/bin",
        },
    },
    Toolchain {
        id: "blood",
        name: "Blood 0.0.24",
        needed_for: "blood",
        method: Method::Script {
            url: "https://raw.githubusercontent.com/anomalyco/blood/v0.0.24/tools/install/install.sh",
            sha256: "274a4dcb8b763c0f565110f77aa764f26b1d46dd071cbed569ecf195ede8adb3",
            version: "0.0.24",
            bin_dir: ".blood/bin",
        },
    },
    Toolchain {
        id: "zig",
        name: "Zig 0.14.0",
        needed_for: "zig",
        method: Method::Archive {
            url: "https://ziglang.org/download/0.14.0/zig-linux-x86_64-0.14.0.tar.xz",
            sha256: "473ec26806133cf4d1918caf1a410f8403a13d979726a9045b421b685031a982",
            unpacks_to: "zig-linux-x86_64-0.14.0",
            dir: "zig-linux-x86_64-0.14.0",
            bin: "zig",
        },
    },
    Toolchain {
        id: "go",
        name: "Go 1.27.5",
        needed_for: "go",
        method: Method::Archive {
            url: "https://go.dev/dl/go1.27.5.linux-amd64.tar.gz",
            sha256: "174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91",
            unpacks_to: "go",
            dir: "go-1.27.5",
            bin: "bin/go",
        },
    },
    Toolchain {
        id: "c",
        name: "Clang or GCC",
        needed_for: "c, cpp",
        method: Method::Manual(
            "your system's packages, for example `sudo apt-get install clang gcc g++ lld`",
        ),
    },
    Toolchain {
        id: "rattle",
        name: "Rattle",
        needed_for: "rattle",
        method: Method::Manual("its own repository; there is no pinned release to verify"),
    },
];

/// Every toolchain the forge knows about.
pub fn toolchains() -> &'static [Toolchain] {
    TOOLCHAINS
}

/// Finds a toolchain by its id or by the names people use for the language.
pub fn find(name: &str) -> Option<&'static Toolchain> {
    let wanted = name.trim().to_ascii_lowercase();
    let id = match wanted.as_str() {
        "rs" | "cargo" => "rust",
        "cpp" | "c++" | "cxx" | "clang" | "gcc" => "c",
        "golang" => "go",
        other => other,
    };
    TOOLCHAINS.iter().find(|t| t.id == id)
}

impl Toolchain {
    pub fn is_installed(&self, tc: &ToolchainStatus) -> bool {
        self.installed_version(tc).is_some()
    }

    pub fn installed_version(&self, tc: &ToolchainStatus) -> Option<String> {
        match self.id {
            "rust" => tc.cargo_version.clone(),
            "forge" => tc.forge_version.clone(),
            "blood" => tc.blood_version.clone(),
            "zig" => self.pinned_version(tc.zig_version.as_deref()),
            "c" => tc.clang_version.clone().or_else(|| tc.gcc_version.clone()),
            "go" => self.pinned_version(tc.go_version.as_deref()),
            "rattle" => tc.rattle_version.clone(),
            _ => None,
        }
    }

    fn pinned_version(&self, detected: Option<&str>) -> Option<String> {
        let detected = detected?;
        let (_, expected) = self.name.split_once(' ')?;
        let version = if self.id == "go" {
            detected
                .strip_prefix("go version go")?
                .split_whitespace()
                .next()?
        } else {
            detected
        };
        (version == expected).then(|| detected.to_owned())
    }

    /// What installing would do here, without doing any of it.
    pub fn plan(&'static self) -> Result<Plan, String> {
        let (url, sha256) = match self.method {
            Method::Manual(how) => {
                return Err(format!(
                    "{} is not installed by koval. Get it from {how}",
                    self.name
                ));
            }
            Method::Archive { url, sha256, .. } | Method::Script { url, sha256, .. } => {
                (url, sha256)
            }
        };
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err(format!(
                "koval installs {} only on Linux x86_64. Official source: {url}",
                self.name
            ));
        }
        let home = std::env::var_os("HOME").ok_or("HOME is not set")?;
        Ok(Plan {
            toolchain: self,
            url,
            sha256,
            home: PathBuf::from(home),
        })
    }
}

/// One installation, ready to be shown and then carried out.
#[derive(Debug, Clone)]
pub struct Plan {
    pub toolchain: &'static Toolchain,
    pub url: &'static str,
    pub sha256: &'static str,
    home: PathBuf,
}

impl Plan {
    /// Folder that has to be in `PATH` afterwards.
    pub fn bin_dir(&self) -> PathBuf {
        match self.toolchain.method {
            Method::Script { bin_dir, .. } => self.home.join(bin_dir),
            _ => self.home.join(".local/bin"),
        }
    }

    /// What it is, where it comes from, how much it weighs and where it goes.
    pub fn describe(&self) -> String {
        let size = match (download_size(self.url), self.toolchain.method) {
            (Some(bytes), Method::Script { .. }) => format!(
                "{} KB for the installer, which then downloads the release and checks it",
                bytes.div_ceil(1024)
            ),
            (Some(bytes), _) => format!("{:.0} MB to download", bytes as f64 / 1e6),
            (None, _) => "unknown, the server did not say".into(),
        };
        format!(
            "{}\n  from    {}\n  size    {size}\n  sha256  {}\n  into    {}",
            self.toolchain.name,
            self.url,
            self.sha256,
            self.bin_dir().display()
        )
    }
}

fn curl() -> Command {
    let mut cmd = Command::new("curl");
    strip_secret_env_vars(&mut cmd);
    cmd.args(["--proto", "=https", "--tlsv1.2", "-fsSL", "--retry", "3"]);
    cmd
}

/// Asks the server for the size without downloading the file.
fn download_size(url: &str) -> Option<u64> {
    let out = curl()
        .args(["--head", "--max-time", "20", url])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(key, _)| key.trim().eq_ignore_ascii_case("content-length"))
        .filter_map(|(_, value)| value.trim().parse().ok())
        .next_back()
        .filter(|&bytes| bytes > 0)
}

fn run(cmd: &mut Command, what: &str) -> Result<(), String> {
    // Whoever calls this may be talking a protocol over its own stdin and stdout.
    let status = cmd
        .stdin(Stdio::null())
        .stdout(std::io::stderr())
        .status()
        .map_err(|e| format!("{what}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{what} failed ({status})"))
    }
}

/// Fails unless `file` has exactly the expected digest.
fn verify(file: &Path, expected: &str) -> Result<(), String> {
    let bytes = fs::read(file).map_err(|e| format!("reading {}: {e}", file.display()))?;
    let actual = sha256_hex(&bytes);
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "checksum mismatch, nothing was installed\n  expected {expected}\n  got      {actual}"
        ))
    }
}

fn staging_parent(home: &Path, method: Method) -> PathBuf {
    match method {
        Method::Archive { .. } => home.join(".local"),
        _ => home.join(".cache/koval"),
    }
}

/// Creates something under a name nobody uses. An interrupted setup can leave its own behind, and
/// a later process can get the same id.
fn create_unused(
    parent: &Path,
    prefix: &str,
    create: impl Fn(&Path) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    let mut attempt = 0u32;
    loop {
        let path = parent.join(format!("{prefix}-{}-{attempt}", std::process::id()));
        match create(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 1000 => {
                attempt += 1;
            }
            result => return result.map(|()| path),
        }
    }
}

/// Downloads, verifies and installs. The file is not run or unpacked before its digest matches.
pub fn install(plan: &Plan) -> Result<(), String> {
    let parent = staging_parent(&plan.home, plan.toolchain.method);
    fs::create_dir_all(&parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
    let work = create_unused(&parent, &format!(".setup-{}", plan.toolchain.id), |path| {
        fs::create_dir(path)
    })
    .map_err(|e| format!("creating a work directory in {}: {e}", parent.display()))?;
    let result = install_from(plan, &work);
    // A failed rollback can leave the only copy of the old installation here.
    if result.is_ok() || matches!(work.join("previous").try_exists(), Ok(false)) {
        let _ = fs::remove_dir_all(&work);
    }
    result
}

fn install_from(plan: &Plan, work: &Path) -> Result<(), String> {
    let file = work.join("download");
    run(curl().arg("-o").arg(&file).arg(plan.url), "download")?;
    verify(&file, plan.sha256)?;

    match plan.toolchain.method {
        Method::Script { version, .. } => {
            let mut cmd = Command::new("sh");
            strip_secret_env_vars(&mut cmd);
            run(
                cmd.arg(&file).args(["--version", version]),
                "official installer",
            )
        }
        Method::Archive {
            unpacks_to,
            dir,
            bin,
            ..
        } => {
            run(
                Command::new("tar")
                    .arg("-xf")
                    .arg(&file)
                    .arg("-C")
                    .arg(work),
                "unpacking",
            )?;
            let local = plan.home.join(".local");
            let target = local.join(dir);
            install_archive(work, &work.join(unpacks_to), &target, bin, &plan.bin_dir())
        }
        Method::Manual(how) => Err(format!("install it from {how}")),
    }
}

// Compare with the verified release without executing the existing compiler.
fn matches_release(staged: &Path, installed: &Path) -> std::io::Result<bool> {
    use std::io::Read;
    let expected = fs::symlink_metadata(staged)?;
    let actual = match fs::symlink_metadata(installed) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    if expected.file_type() != actual.file_type() {
        return Ok(false);
    }
    if expected.is_dir() {
        for entry in fs::read_dir(staged)? {
            let entry = entry?;
            if !matches_release(&entry.path(), &installed.join(entry.file_name()))? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if !expected.is_file() || expected.len() != actual.len() {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if expected.permissions().mode() & 0o111 != actual.permissions().mode() & 0o111 {
            return Ok(false);
        }
    }
    let (mut a, mut b) = (fs::File::open(staged)?, fs::File::open(installed)?);
    let (mut left, mut right) = ([0; 8192], [0; 8192]);
    loop {
        let n = a.read(&mut left)?;
        if n == 0 {
            return Ok(true);
        }
        b.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
    }
}

fn install_archive(
    work: &Path,
    staged: &Path,
    target: &Path,
    bin: &str,
    bin_dir: &Path,
) -> Result<(), String> {
    if !fs::symlink_metadata(staged.join(bin)).is_ok_and(|m| m.is_file()) {
        return Err(format!("missing program in verified archive: {bin}"));
    }
    let previous = work.join("previous");
    let replace = match fs::symlink_metadata(target) {
        Ok(meta) if !meta.is_dir() => {
            return Err(format!("{} is not a directory", target.display()));
        }
        Ok(_) => {
            if matches_release(staged, target).map_err(|e| e.to_string())? {
                return link(&target.join(bin), bin_dir);
            }
            fs::rename(target, &previous).map_err(|e| e.to_string())?;
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(e.to_string()),
    };
    let result = fs::rename(staged, target)
        .map_err(|e| format!("moving into {}: {e}", target.display()))
        .and_then(|()| {
            link(&target.join(bin), bin_dir).inspect_err(|_| {
                let _ = fs::rename(target, staged);
            })
        });
    if let Err(error) = &result
        && replace
        && let Err(e) = fs::rename(&previous, target)
    {
        return Err(format!(
            "{error}. Rollback failed: {e}. Backup: {}",
            previous.display()
        ));
    }
    result
}

/// Links `program` from `bin_dir`, replacing an older link but never a real file.
#[cfg(unix)]
fn link(program: &Path, bin_dir: &Path) -> Result<(), String> {
    let name = program.file_name().ok_or("program without a name")?;
    let at = bin_dir.join(name);
    fs::create_dir_all(bin_dir).map_err(|e| e.to_string())?;
    if let Ok(meta) = fs::symlink_metadata(&at)
        && !meta.file_type().is_symlink()
    {
        return Err(format!("{} exists and is not a link", at.display()));
    }
    // Beside its destination, because `bin_dir` can be in another filesystem.
    create_unused(bin_dir, ".koval-link", |path| {
        std::os::unix::fs::symlink(program, path)
    })
    .and_then(|pending| {
        fs::rename(&pending, &at).inspect_err(|_| {
            let _ = fs::remove_file(&pending);
        })
    })
    .map_err(|e| format!("linking {}: {e}", at.display()))
}

#[cfg(not(unix))]
fn link(_: &Path, _: &Path) -> Result<(), String> {
    Err("only supported on Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leftovers_of_an_interrupted_setup_do_not_block_the_next_one() {
        let tmp = crate::sandbox::PrivateDir::new("setup").unwrap();
        let make = || create_unused(tmp.path(), ".setup-zig", |p| fs::create_dir(p)).unwrap();
        let (first, second) = (make(), make());
        assert_ne!(first, second);
        assert!(first.is_dir() && second.is_dir());
        let missing = tmp.path().join("missing");
        assert!(create_unused(&missing, "x", |p| fs::create_dir(p)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn links_are_made_beside_their_destination() {
        let tmp = crate::sandbox::PrivateDir::new("link").unwrap();
        let (old, new) = (tmp.path().join("old/zig"), tmp.path().join("new/zig"));
        let bin = tmp.path().join("bin");
        link(&old, &bin).unwrap();
        link(&new, &bin).unwrap();
        assert_eq!(fs::read_link(bin.join("zig")).unwrap(), new);
        assert_eq!(fs::read_dir(&bin).unwrap().count(), 1);

        // A name too long to be linked makes the rename fail after the pending link exists.
        assert!(link(&tmp.path().join("z".repeat(300)), &bin).is_err());
        assert_eq!(fs::read_dir(&bin).unwrap().count(), 1);
    }

    #[test]
    fn every_download_is_https_and_pinned_by_a_full_digest() {
        for tool in toolchains() {
            if let Method::Archive { url, sha256, .. } | Method::Script { url, sha256, .. } =
                tool.method
            {
                assert!(url.starts_with("https://"), "{}", tool.id);
                assert_eq!(sha256.len(), 64, "{}", tool.id);
                assert!(sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn archives_are_staged_beside_their_destination() {
        let home = Path::new("home");
        for id in ["zig", "go"] {
            let method = find(id).unwrap().method;
            assert_eq!(staging_parent(home, method), home.join(".local"));
        }
    }

    #[test]
    fn language_names_lead_to_their_toolchain() {
        assert_eq!(find("C++").unwrap().id, "c");
        assert_eq!(find("rs").unwrap().id, "rust");
        assert!(find("cobble").is_none());
    }

    #[test]
    fn a_file_with_another_digest_is_refused() {
        let file = std::env::temp_dir().join(format!("koval_verify_{}", std::process::id()));
        fs::write(&file, b"tampered").unwrap();
        let err = verify(&file, &sha256_hex(b"original")).unwrap_err();
        fs::remove_file(&file).unwrap();
        assert!(err.contains("nothing was installed"), "{err}");
    }

    #[test]
    fn what_the_system_provides_is_explained_and_not_downloaded() {
        let err = find("c").unwrap().plan().unwrap_err();
        assert!(err.contains("not installed by koval"), "{err}");
    }
}
