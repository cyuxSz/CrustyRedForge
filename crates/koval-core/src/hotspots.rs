#![forbid(unsafe_code)]

//! Where a program spends its work, its heap and its size, to know what is worth improving.
//!
//! Work and heap come from Valgrind, which counts instead of timing, so two runs say the same.
//! The size comes from the symbols of the program.

use crate::oracle::sha256_hex;
use crate::program::{Case, Invocation, Prepared, fresh_folder, program_path};
use crate::sandbox::{PrivateDir, resolve_exe_path};
use crate::supervisor::{Limits, run_supervised};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const NO_SYMBOLS: &str = "the program has no symbols; build it without `strip`";

/// One function and what it costs by itself, without the functions it calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spot {
    pub name: String,
    pub amount: u64,
    /// Part of the total. It is also the most that improving this function alone can save.
    pub percent: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Costs {
    pub total: u64,
    pub spots: Vec<Spot>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HotspotReport {
    /// Fingerprint of the program that was measured.
    pub program_sha256: String,
    /// Another one than zero usually means that what was measured is an error.
    pub exit_code: i32,
    /// Instructions the program ran. Waiting for the disk, the network or a lock is not here.
    pub instructions: Option<Costs>,
    /// Bytes of the heap at the moment it was largest.
    pub heap_at_peak: Option<Costs>,
    /// Bytes of the file.
    pub file_bytes: Option<Costs>,
    /// What could not be measured, and why.
    pub missing: Vec<String>,
}

/// What tells two functions with the same name apart: the name and where it is.
type Function = (String, String);

impl Costs {
    fn new(mut by_function: HashMap<Function, u64>, total: u64, top: usize) -> Self {
        by_function.retain(|_, amount| *amount > 0);
        let mut same_name: HashMap<String, usize> = HashMap::new();
        for (name, _) in by_function.keys() {
            *same_name.entry(name.clone()).or_default() += 1;
        }
        let mut spots: Vec<Spot> = by_function
            .into_iter()
            .map(|((name, place), amount)| Spot {
                name: if same_name[&name] > 1 {
                    format!("{name} ({place})")
                } else {
                    name
                },
                amount,
                percent: 100.0 * amount as f64 / total.max(1) as f64,
            })
            .collect();
        spots.sort_by(|a, b| b.amount.cmp(&a.amount).then_with(|| a.name.cmp(&b.name)));
        spots.truncate(top);
        Self { total, spots }
    }

    /// Whether most of what is shown has no name, as in a program built with `strip`.
    fn is_nameless(&self) -> bool {
        let (mut named, mut nameless) = (0, 0);
        for spot in &self.spots {
            if spot.name.starts_with("0x") || spot.name.starts_with("???") {
                nameless += spot.amount;
            } else {
                named += spot.amount;
            }
        }
        nameless > named
    }
}

/// A file, or the program or library when the file is not known.
fn place_of(file: &str, object: &str) -> String {
    if matches!(file, "" | "???") {
        object.into()
    } else {
        file.into()
    }
}

/// `(12) name` the first time and `(12)` from then on.
fn callgrind_name(names: &mut HashMap<String, String>, text: &str) -> String {
    let Some((id, name)) = text.strip_prefix('(').and_then(|t| t.split_once(')')) else {
        return text.trim().into();
    };
    let name = name.trim();
    if !name.is_empty() {
        names.insert(id.into(), name.into());
    }
    names.get(id).cloned().unwrap_or_else(|| text.into())
}

/// Instructions of each function by itself, from the file Callgrind writes.
fn parse_callgrind(text: &str, top: usize) -> Costs {
    // Functions, files and objects are numbered apart.
    let (mut names, mut files, mut objects) = (HashMap::new(), HashMap::new(), HashMap::new());
    let (mut file, mut object) = (String::new(), String::new());
    let mut costs: HashMap<Function, u64> = HashMap::new();
    let mut current = Function::default();
    let mut total = 0;
    let mut is_call = false;
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("fn=") {
            let name = callgrind_name(&mut names, name);
            // Each depth of a recursive function has its own number.
            let name = match name.rsplit_once('\'') {
                Some((base, depth)) if depth.parse::<u32>().is_ok() => base.into(),
                _ => name,
            };
            current = (name, place_of(&file, &object));
        } else if let Some(name) = ["fl=", "fi=", "fe="]
            .iter()
            .find_map(|key| line.strip_prefix(key))
        {
            file = callgrind_name(&mut files, name);
        } else if let Some(name) = line.strip_prefix("ob=") {
            object = callgrind_name(&mut objects, name);
        } else if let Some(name) = line.strip_prefix("cfn=") {
            callgrind_name(&mut names, name);
        } else if let Some(name) = ["cfi=", "cfl="]
            .iter()
            .find_map(|key| line.strip_prefix(key))
        {
            callgrind_name(&mut files, name);
        } else if let Some(name) = line.strip_prefix("cob=") {
            callgrind_name(&mut objects, name);
        } else if line.starts_with("calls=") {
            // The next line is the cost of the call, which belongs to the other function.
            is_call = true;
        } else if line.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '*')) {
            let cost = line.split_ascii_whitespace().nth(1);
            if let Some(cost) = cost.and_then(|c| c.parse::<u64>().ok())
                && !is_call
            {
                *costs.entry(current.clone()).or_default() += cost;
                total += cost;
            }
            is_call = false;
        }
    }
    Costs::new(costs, total, top)
}

/// Functions that only pass a request for memory on. Who asked is further up.
fn only_allocates(name: &str) -> bool {
    matches!(
        name,
        "malloc"
            | "calloc"
            | "realloc"
            | "reallocarray"
            | "memalign"
            | "aligned_alloc"
            | "posix_memalign"
    ) || [
        "operator new",
        "alloc::",
        "<alloc::",
        "core::",
        "<core::",
        "std::",
        "<std::",
        "hashbrown::",
        "<hashbrown::",
        "__rust",
        "__rdl",
        "__rg",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

/// Bytes each function kept when the heap was largest, from the file DHAT writes.
fn parse_dhat(text: &str, top: usize) -> Result<Costs, String> {
    #[derive(Deserialize)]
    struct Dhat {
        pps: Vec<Point>,
        ftbl: Vec<String>,
    }
    #[derive(Deserialize)]
    struct Point {
        #[serde(default)]
        gb: u64,
        fs: Vec<usize>,
    }
    let dhat: Dhat = serde_json::from_str(text).map_err(|e| format!("unreadable report: {e}"))?;
    let name = |frame: &usize| {
        // `0x1234: name (file.rs:10)`, or `(in library)` without the file.
        let text = dhat.ftbl.get(*frame)?;
        let text = text
            .split_once(": ")
            .map_or(text.as_str(), |(_, name)| name);
        let (name, place) = text.rsplit_once(" (").unwrap_or((text, ""));
        let place = place.trim_end_matches(')');
        let place = place.rsplit_once(':').map_or(place, |(file, _)| file);
        Some((name, place.strip_prefix("in ").unwrap_or(place)))
    };
    let mut costs: HashMap<Function, u64> = HashMap::new();
    let mut total = 0;
    for point in &dhat.pps {
        let mut frames = point.fs.iter().filter_map(name);
        let first = frames.clone().next();
        let who = frames.find(|(name, _)| !only_allocates(name)).or(first);
        let (name, place) = who.unwrap_or(("unknown", ""));
        *costs.entry((name.into(), place.into())).or_default() += point.gb;
        total += point.gb;
    }
    Ok(Costs::new(costs, total, top))
}

/// Size of each symbol from `nm --print-size --demangle`: address, size, kind and name.
fn parse_nm(text: &str, file_bytes: u64, top: usize) -> Costs {
    let mut symbols = Vec::new();
    for line in text.lines() {
        let mut fields = line.splitn(4, ' ');
        let (Some(address), Some(size), Some(kind), Some(name)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let hex = |text| u64::from_str_radix(text, 16).ok();
        // Zeroed data takes no room in the file.
        if let (Some(from), Some(size)) = (hex(address), hex(size))
            && !matches!(kind, "b" | "B")
        {
            symbols.push((from, from.saturating_add(size), name));
        }
    }
    symbols.sort_unstable();
    let mut costs: HashMap<Function, u64> = HashMap::new();
    let (mut named, mut end) = (0, 0);
    for (from, to, name) in symbols {
        // Two names can share a part, which only counts once.
        let size = to.saturating_sub(from.max(end));
        end = end.max(to);
        let function = (name.into(), format!("at 0x{from:x}"));
        *costs.entry(function).or_default() += size;
        named += size;
    }
    if named > 0 {
        let rest = file_bytes.saturating_sub(named);
        costs.insert(
            (
                "(not in any symbol: debug data, tables, constants)".into(),
                String::new(),
            ),
            rest,
        );
    }
    Costs::new(costs, file_bytes, top)
}

struct Tool<'a> {
    case: &'a Prepared<'a>,
    program: Invocation<'a>,
    valgrind: PathBuf,
    exit_code: i32,
    timeout_ms: u64,
}

impl Tool<'_> {
    /// Runs the program and those it starts under one tool of Valgrind. Each process leaves a
    /// report: returns the costs of the largest and how many others there were.
    fn run(
        &self,
        tool: &str,
        parse: impl Fn(&str) -> Result<Costs, String>,
    ) -> Result<(Costs, usize), String> {
        let out = PrivateDir::new("koval_hotspots").map_err(|e| e.to_string())?;
        let dir = fresh_folder(self.case.files.as_deref())?;
        let mut cmd = Command::new(&self.valgrind);
        cmd.arg(format!("--tool={tool}"))
            .arg("--trace-children=yes")
            .arg(format!("--{tool}-out-file={}/%p", out.path().display()));
        if tool == "callgrind" {
            // The reader expects one position in each line.
            cmd.args(["--dump-instr=no", "--dump-line=yes"]);
        }
        cmd.arg(self.program.program).args(self.program.args);
        self.program.prepare(&mut cmd, dir.path());
        let limits = Limits {
            end_leftovers: true,
            ..Limits::with_timeout(self.timeout_ms)
        };
        let run = run_supervised(cmd, self.program.input()?, false, &limits)?;
        if run.status.code() != Some(self.exit_code) {
            return Err(format!("the program does not end the same under {tool}"));
        }
        let mut largest: Option<Costs> = None;
        let mut reports = 0;
        for entry in std::fs::read_dir(out.path()).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            reports += 1;
            let costs = parse(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)?;
            if largest.as_ref().is_none_or(|l| costs.total > l.total) {
                largest = Some(costs);
            }
        }
        let largest = largest.ok_or_else(|| format!("{tool} wrote no report"))?;
        Ok((largest, reports - 1))
    }
}

fn symbols(program: &Path, file_bytes: u64, top: usize) -> Result<Costs, String> {
    let nm = ["nm", "llvm-nm"]
        .iter()
        .find_map(|name| resolve_exe_path(name))
        .ok_or("needs `nm` (binutils)")?;
    let mut cmd = Command::new(nm);
    cmd.args([
        "--print-size",
        "--size-sort",
        "--demangle",
        "--defined-only",
    ])
    .arg(program)
    .env_clear();
    let input = crate::supervisor::StdinSource::Null;
    let run = run_supervised(cmd, input, true, &Limits::with_timeout(60_000))?;
    let costs = parse_nm(&String::from_utf8_lossy(&run.stdout), file_bytes, top);
    if costs.spots.is_empty() {
        return Err(NO_SYMBOLS.into());
    }
    Ok(costs)
}

/// Measures one run of a program of the user. It fails only when the program cannot run; a tool
/// that is not here is listed in the report. `tool_timeout_ms` is for each of the two runs under
/// Valgrind, which is tens of times slower than the program alone.
pub fn find_hotspots(
    program: &Path,
    case: &Case,
    top: usize,
    tool_timeout_ms: u64,
    on_step: impl Fn(&str),
) -> Result<HotspotReport, String> {
    let (program, file_bytes) = program_path(program)?;
    let content = std::fs::read(&program).map_err(|e| e.to_string())?;
    let case = case.prepare()?;
    let top = top.max(1);
    let mut report = HotspotReport {
        program_sha256: sha256_hex(&content),
        ..Default::default()
    };
    on_step("Checking that the program runs");
    let (answer, _) = case.run(&case.invoke(&program, &case.case.args))?;
    report.exit_code = answer.exit_code;

    match resolve_exe_path("valgrind").filter(|_| cfg!(target_os = "linux")) {
        Some(valgrind) => {
            let tool = Tool {
                case: &case,
                program: case.invoke(&program, &case.case.args),
                valgrind,
                exit_code: answer.exit_code,
                timeout_ms: tool_timeout_ms,
            };
            let other_processes = |what: &str, others: usize| {
                (others > 0).then(|| {
                    format!("{what} of {others} more processes: only the largest one is shown")
                })
            };
            on_step("Counting the instructions of each function");
            match tool.run("callgrind", |text| Ok(parse_callgrind(text, top))) {
                Ok((costs, others)) => {
                    report.missing.extend(other_processes("work", others));
                    if costs.is_nameless() {
                        report.missing.push(format!("most names: {NO_SYMBOLS}"));
                    }
                    report.instructions = Some(costs);
                }
                Err(e) => report.missing.push(format!("work: {e}")),
            }
            on_step("Finding who holds the memory");
            match tool.run("dhat", |text| parse_dhat(text, top)) {
                Ok((costs, _)) if costs.is_nameless() => {
                    report
                        .missing
                        .push(format!("who holds the memory: {NO_SYMBOLS}"));
                }
                Ok((costs, others)) => {
                    report.missing.extend(other_processes("memory", others));
                    report.heap_at_peak = Some(costs);
                }
                Err(e) => report.missing.push(format!("memory: {e}")),
            }
        }
        None => report
            .missing
            .push("work and memory: they need Linux with `valgrind` installed".into()),
    }
    on_step("Reading what takes room in the file");
    match symbols(&program, file_bytes, top) {
        Ok(costs) => report.file_bytes = Some(costs),
        Err(e) => report.missing.push(format!("size: {e}")),
    }
    Ok(report)
}

impl HotspotReport {
    pub fn summary(&self) -> String {
        let mut lines = Vec::new();
        if self.exit_code != 0 {
            lines.push(format!(
                "Careful: the program ended with code {}, so this may only be its error",
                self.exit_code
            ));
        }
        for (title, unit, costs) in [
            ("Work", "instructions", &self.instructions),
            ("Memory at its peak", "bytes of heap", &self.heap_at_peak),
            ("Size", "bytes of the file", &self.file_bytes),
        ] {
            let Some(costs) = costs else { continue };
            lines.push(format!("{title}: {} {unit}", costs.total));
            for spot in &costs.spots {
                let name: String = spot.name.chars().take(100).collect();
                lines.push(format!("  {:>5.1}%  {name}", spot.percent));
            }
            lines.push(String::new());
        }
        lines.push(
            "Each percentage is the most that improving that function alone can save.".into(),
        );
        lines.extend(self.missing.iter().map(|m| format!("Not measured, {m}")));
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_part_of_the_file_counts_once() {
        let costs = parse_nm("1000 c00 T a\n1100 c00 T b\n", 4096, 9);
        let sum: u64 = costs.spots.iter().map(|s| s.amount).sum();
        assert_eq!((sum, costs.spots[0].amount), (4096, 0xc00));
    }

    #[test]
    fn a_program_without_symbols_is_noticed() {
        let nameless = |name: &str| {
            let function = |name: &str| (name.to_string(), String::new());
            let costs = HashMap::from([(function(name), 90), (function("main"), 10)]);
            Costs::new(costs, 100, 5).is_nameless()
        };
        assert!(nameless("0x1a6ac0") && nameless("???") && !nameless("work"));
    }

    fn named(costs: &Costs) -> Vec<(&str, u64)> {
        let spots = costs.spots.iter();
        spots.map(|s| (s.name.as_str(), s.amount)).collect()
    }

    #[test]
    fn a_call_costs_the_function_that_does_the_work() {
        let costs = parse_callgrind(
            "events: Ir\nfl=(1) a.c\nfn=(1) main\n16 400\n+2 100\ncfn=(2) work\ncalls=1 50\n16 9000\n* 7\n\n\
             fn=(2)\n50 8000\nfn=(3) work'2\n50 1000\n\ntotals: 9507\n",
            5,
        );
        assert_eq!(costs.total, 9507);
        // The second depth of a recursive function adds to the first.
        assert_eq!(named(&costs), [("work", 9000), ("main", 507)]);
        assert!((costs.spots[0].percent - 94.67).abs() < 0.01);
    }

    #[test]
    fn functions_with_the_same_name_stay_apart() {
        let costs = parse_callgrind(
            "ob=(1) app\nfl=(1) a.c\nfn=(1) main\n1 5\ncfi=(2) b.c\ncfn=(2) work\ncalls=1 9\n2 70\n\n\
             fl=(2)\nfn=(2)\n9 30\nfi=(3) inline.h\n4 40\nfe=(2)\n9 1\n\n\
             fl=(1)\nfn=(3) work\n5 20\n",
            5,
        );
        assert_eq!(
            named(&costs),
            [("work (b.c)", 71), ("work (a.c)", 20), ("main", 5)]
        );
        let costs = parse_nm("1000 26 t work\n2000 26 t work\n", 0x4c, 5);
        assert_eq!(
            named(&costs),
            [("work (at 0x1000)", 38), ("work (at 0x2000)", 38)]
        );
        let costs = parse_dhat(
            r#"{"pps":[{"gb":7,"fs":[0,1]},{"gb":5,"fs":[0,2]},{"gb":3,"fs":[0,3]}],
              "ftbl":["0x1: malloc (vg_replace_malloc.c:1)","0x2: work (a.c:3)",
                "0x3: work (in /lib/b.so)","0x4: reallocate_table (a.c:9)"]}"#,
            5,
        )
        .unwrap();
        assert_eq!(
            named(&costs),
            [
                ("work (a.c)", 7),
                ("work (/lib/b.so)", 5),
                ("reallocate_table", 3)
            ]
        );
    }

    #[test]
    fn memory_belongs_to_whoever_asked_for_it() {
        let costs = parse_dhat(
            r#"{"dhatFileVersion":2,"pps":[
                {"tb":900,"gb":600,"fs":[1,2,3]},
                {"tb":100,"gb":0,"fs":[1,3]},
                {"tb":400,"gb":400,"fs":[1,2]}],
              "ftbl":["[root]","0x1: malloc (vg_replace_malloc.c:1)",
                "0x2: alloc::raw_vec::grow (raw_vec.rs:2)","0x3: app::load (main.rs:3)"]}"#,
            5,
        )
        .unwrap();
        assert_eq!(costs.total, 1000);
        assert_eq!(named(&costs), [("app::load", 600), ("malloc", 400)]);
        assert!(parse_dhat("{}", 5).is_err());
    }

    #[test]
    fn zeroed_data_and_shared_addresses_do_not_take_room_twice() {
        let costs = parse_nm(
            "0000000000001000 0000000000000010 t small\n\
             0000000000002000 0000000000000100 T app::run(int, int)\n\
             0000000000002000 0000000000000100 T the same code\n\
             0000000000003000 0000000000010000 b zeroed\n",
            1000,
            2,
        );
        assert_eq!(costs.total, 1000);
        assert_eq!(costs.spots[0].amount, 1000 - 0x110);
        assert_eq!(costs.spots[1].name, "app::run(int, int)");
        assert!(parse_nm("nm: no symbols\n", 10, 5).spots.is_empty());
    }
}
