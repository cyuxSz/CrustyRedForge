#![forbid(unsafe_code)]

//! Token-level half of the Gate 0 source filter.
//!
//! `contract.rs` looks for banned spellings byte by byte, which is fast but only sees the exact
//! spelling: `std :: fs`, `use std as s; s::fs` or a comment in the middle of a path go through.
//! This pass splits the source into tokens first, so spacing, comments, raw identifiers and
//! renames do not matter. It narrows what reaches a compiler; the sandbox is what contains a
//! candidate at run time.

use crate::contract::Language;
use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok<'a> {
    Ident(&'a str),
    /// Zig `@name`.
    Builtin(&'a str),
    Str(&'a str),
    Header(&'a str),
    /// `::`
    PathSep,
    Punct(u8),
    /// Numbers, character literals, lifetimes and `!=`: they only separate other tokens.
    Other,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

const IDENT_BYTE: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = (b as u8).is_ascii_alphanumeric() || b as u8 == b'_' || b >= 0x80;
        b += 1;
    }
    table
};

fn is_ident_byte(b: u8) -> bool {
    IDENT_BYTE[b as usize]
}

fn run_end(bytes: &[u8], from: usize, keep: impl Fn(u8) -> bool) -> usize {
    bytes[from..]
        .iter()
        .position(|&b| !keep(b))
        .map_or(bytes.len(), |n| from + n)
}

/// Index just past the closing quote of a literal whose body starts at `from`. In C, C++ and Zig
/// a literal cannot span lines: a lone quote in text the compiler skips (`#if 0`, `#error`) must
/// not hide what comes after it.
fn quoted_end(bytes: &[u8], from: usize, quote: u8, lang: Language) -> usize {
    let single_line = matches!(
        lang,
        Language::C | Language::Cpp | Language::Zig | Language::Go
    );
    let mut i = from;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' if single_line => return i,
            b'\\' if single_line && bytes.get(i + 1) == Some(&b'\n') => return i + 1,
            b'\\' => i += 2,
            b if b == quote => return i + 1,
            _ => i += 1,
        }
    }
    bytes.len()
}

fn block_comment_end(bytes: &[u8], from: usize, nested: bool) -> usize {
    let mut i = from;
    let mut depth = 1usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"*/") {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else if nested && bytes[i..].starts_with(b"/*") {
            depth += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    bytes.len()
}

/// Index just past `terminator`, or the end of the source when it never comes.
fn past(src: &str, from: usize, terminator: &str) -> usize {
    src.get(from..)
        .and_then(|rest| rest.find(terminator))
        .map_or(src.len(), |n| from + n + terminator.len())
}

/// End of a Rust raw string whose `#`s or quote start at `from` (just past the prefix).
fn rust_raw_string_end(src: &str, from: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let open = run_end(bytes, from, |b| b == b'#');
    if bytes.get(open) != Some(&b'"') {
        return None;
    }
    let close = format!("\"{}", "#".repeat(open - from));
    Some(past(src, open + 1, &close))
}

/// End of a C++ raw string `R"delim(...)delim"` whose quote is at `quote`.
fn cpp_raw_string_end(src: &str, quote: usize) -> usize {
    let open = run_end(src.as_bytes(), quote + 1, |b| b != b'(' && b != b'\n');
    let close = format!("){}\"", src.get(quote + 1..open).unwrap_or(""));
    past(src, open, &close)
}

fn tokenize(src: &str, lang: Language) -> Vec<Tok<'_>> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let rust_like = matches!(lang, Language::Rust | Language::Rattle);
    let text = |from: usize, to: usize| src.get(from..to).unwrap_or("");
    let mut toks = Vec::with_capacity(n / 4);
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        match b {
            b if b.is_ascii_whitespace() => i += 1,
            b'/' if next == Some(b'/') => i = run_end(bytes, i, |c| c != b'\n'),
            b'/' if next == Some(b'*') && lang != Language::Zig => {
                i = block_comment_end(
                    bytes,
                    i + 2,
                    !matches!(lang, Language::C | Language::Cpp | Language::Go),
                );
            }
            // Zig multiline string: everything up to the end of the line is text.
            b'\\' if next == Some(b'\\') && lang == Language::Zig => {
                i = run_end(bytes, i, |c| c != b'\n');
                toks.push(Tok::Other);
            }
            b'<' if matches!(lang, Language::C | Language::Cpp)
                && matches!(
                    toks.as_slice(),
                    [.., Tok::Punct(b'#'), Tok::Ident("include")]
                ) =>
            {
                // Within a header name even comment delimiters are literal bytes.
                let end = run_end(bytes, i + 1, |c| c != b'>' && c != b'\n');
                if bytes.get(end) == Some(&b'>') {
                    toks.push(Tok::Header(text(i + 1, end)));
                    i = end + 1;
                } else {
                    toks.push(Tok::Other);
                    i = end;
                }
            }
            b'"' => {
                let end = quoted_end(bytes, i + 1, b'"', lang);
                toks.push(Tok::Str(text(i + 1, end.saturating_sub(1))));
                i = end;
            }
            b'`' if lang == Language::Go => {
                let end = past(src, i + 1, "`");
                toks.push(Tok::Str(text(i + 1, end.saturating_sub(1))));
                i = end;
            }
            b'\'' => {
                let after = i + 1;
                let is_lifetime = rust_like
                    && next.is_some_and(is_ident_start)
                    && src
                        .get(after..)
                        .and_then(|s| s.chars().next())
                        .is_some_and(|c| bytes.get(after + c.len_utf8()) != Some(&b'\''));
                i = if is_lifetime {
                    run_end(bytes, after, is_ident_byte)
                } else {
                    quoted_end(bytes, after, b'\'', lang)
                };
                toks.push(Tok::Other);
            }
            b'@' if lang == Language::Zig && next == Some(b'"') => {
                let end = quoted_end(bytes, i + 2, b'"', lang);
                toks.push(Tok::Ident(text(i + 2, end.saturating_sub(1))));
                i = end;
            }
            b'@' if lang == Language::Zig => {
                let end = run_end(bytes, i + 1, is_ident_byte);
                toks.push(Tok::Builtin(text(i + 1, end)));
                i = end;
            }
            b if b.is_ascii_digit() => {
                // C++ allows `1'000`: that quote does not open a character literal.
                loop {
                    i = run_end(bytes, i, is_ident_byte);
                    let separator = lang == Language::Cpp
                        && bytes.get(i) == Some(&b'\'')
                        && bytes.get(i + 1).copied().is_some_and(is_ident_byte);
                    if !separator {
                        break;
                    }
                    i += 1;
                }
                toks.push(Tok::Other);
            }
            b if is_ident_start(b) => {
                let end = run_end(bytes, i, is_ident_byte);
                let word = text(i, end);
                if rust_like && matches!(word, "r" | "br" | "cr") {
                    if let Some(stop) = rust_raw_string_end(src, end) {
                        toks.push(Tok::Other);
                        i = stop;
                        continue;
                    }
                    if word == "r"
                        && bytes.get(end) == Some(&b'#')
                        && bytes.get(end + 1).copied().is_some_and(is_ident_start)
                    {
                        // `r#fs` names the same thing as `fs`.
                        i = end + 1;
                        continue;
                    }
                }
                if lang == Language::Cpp
                    && matches!(word, "R" | "LR" | "uR" | "UR" | "u8R")
                    && bytes.get(end) == Some(&b'"')
                {
                    toks.push(Tok::Other);
                    i = cpp_raw_string_end(src, end);
                    continue;
                }
                toks.push(Tok::Ident(word));
                i = end;
            }
            b':' if next == Some(b':') => {
                toks.push(Tok::PathSep);
                i += 2;
            }
            b'!' if next == Some(b'=') => {
                toks.push(Tok::Other);
                i += 2;
            }
            _ => {
                toks.push(Tok::Punct(b));
                i += 1;
            }
        }
    }
    toks
}

fn forbidden(what: impl std::fmt::Display) -> String {
    format!("non-deterministic or ambient I/O token forbidden: {what}")
}

fn is_banned_rust_module(name: &str) -> bool {
    matches!(
        name,
        "fs" | "net" | "process" | "env" | "os" | "time" | "thread"
    )
}
fn is_banned_rust_macro(name: &str) -> bool {
    matches!(
        name,
        "env" | "option_env" | "include" | "include_bytes" | "include_str" | "asm" | "global_asm"
    )
}
fn is_banned_rust_attribute(name: &str) -> bool {
    matches!(
        name,
        "link" | "link_name" | "link_section" | "no_mangle" | "export_name" | "path"
    )
}
const MAX_USE_DEPTH: usize = 32;

/// Walks one `use` tree starting at `i` and checks every path it brings into scope. Returns the
/// index of the first token after the tree.
fn check_use_tree<'a>(
    toks: &[Tok<'a>],
    mut i: usize,
    path: &mut Vec<&'a str>,
    depth: usize,
) -> Result<usize, String> {
    if depth > MAX_USE_DEPTH {
        return Err("`use` declaration nested too deeply to be checked".into());
    }
    let base = path.len();
    if toks.get(i) == Some(&Tok::PathSep) {
        i += 1;
    }
    loop {
        match toks.get(i) {
            Some(Tok::Ident(name)) => {
                path.push(name);
                i += 1;
                if is_banned_rust_macro(name) {
                    return Err(forbidden(format!("importing {name}")));
                }
                if toks.get(i) == Some(&Tok::Punct(b'$')) {
                    return Err(forbidden("macro-generated import"));
                }
                if path.first() == Some(&"std")
                    && path.get(1).is_some_and(|m| is_banned_rust_module(m))
                {
                    return Err(forbidden(format!("std::{}", path[1])));
                }
                if toks.get(i) == Some(&Tok::PathSep) {
                    i += 1;
                    continue;
                }
                if toks.get(i) == Some(&Tok::Ident("as")) {
                    let whole_std =
                        path.as_slice() == ["std"] || path.as_slice() == ["std", "self"];
                    if whole_std {
                        return Err(
                            "renaming `std` is forbidden: it hides which modules a candidate uses"
                                .into(),
                        );
                    }
                    i += 2;
                }
            }
            Some(Tok::Punct(b'*')) => {
                if path.as_slice() == ["std"] {
                    return Err(
                        "`use std::*` is forbidden: it hides which modules a candidate uses".into(),
                    );
                }
                i += 1;
            }
            Some(Tok::Punct(b'{')) => {
                i += 1;
                while !matches!(toks.get(i), None | Some(Tok::Punct(b'}'))) {
                    let before = i;
                    i = check_use_tree(toks, i, path, depth + 1)?;
                    if toks.get(i) == Some(&Tok::Punct(b',')) {
                        i += 1;
                    }
                    if i == before {
                        i += 1;
                    }
                }
                i += 1;
            }
            Some(Tok::Punct(b'$')) => return Err(forbidden("macro-generated import")),
            _ => {}
        }
        path.truncate(base);
        return Ok(i);
    }
}

// Check macro arguments before the import walker skips whole use trees.
fn check_rust_macros(toks: &[Tok<'_>]) -> Result<(), String> {
    use Tok::{Ident, PathSep, Punct};
    let mut depth = 0usize;
    let mut args = None;
    // Without macros of its own, a candidate only has those of `std`, which take expressions: their
    // paths are checked like any other.
    let own_macros = toks.contains(&Ident("macro_rules"));
    for (i, tok) in toks.iter().enumerate() {
        match &toks[i..] {
            [Ident("extern"), Ident("crate"), ..] => return Err(forbidden("extern crate")),
            [Punct(b'$'), Ident(_), PathSep | Punct(b'!'), ..]
            | [PathSep, Punct(b'$'), ..]
            | [Ident("std"), Punct(b'$'), ..]
            | [Punct(b'#'), Punct(b'$'), ..]
            | [Punct(b'#'), Punct(b'!'), Punct(b'$'), ..] => {
                return Err(forbidden("macro-generated path, invocation or attribute"));
            }
            [Ident("debug_assertions" | "overflow_checks"), ..] => {
                return Err(forbidden("build configuration"));
            }
            _ => {}
        }
        match tok {
            Punct(b'(' | b'[' | b'{') => {
                depth += 1;
                if args.is_none()
                    && i >= 2
                    && toks[i - 1] == Punct(b'!')
                    && matches!(toks[i - 2], Ident(_))
                {
                    args = Some(depth);
                }
            }
            Punct(b')' | b']' | b'}') => {
                if args == Some(depth) {
                    args = None;
                }
                depth = depth.saturating_sub(1);
            }
            // A lone `#` could become an attribute once the macro puts it before a bracket.
            Punct(b'#')
                if args.is_some() && !matches!(toks.get(i + 1), Some(Punct(b'[' | b'!'))) =>
            {
                return Err(forbidden("macro argument #"));
            }
            Ident("std")
                if !own_macros && matches!(toks.get(i + 1..), Some([PathSep, Ident(_), ..])) => {}
            Ident(name)
                if args.is_some()
                    && (matches!(*name, "std" | "fs")
                        || is_banned_rust_macro(name)
                        || name.starts_with("include_")) =>
            {
                return Err(forbidden(format!("macro argument {name}")));
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_rust(toks: &[Tok<'_>]) -> Result<(), String> {
    check_rust_macros(toks)?;
    let mut attribute_end = 0;
    let mut i = 0usize;
    while i < toks.len() {
        match toks[i] {
            // `use<'a>` inside a bound is not an import.
            Tok::Ident("use") if toks.get(i + 1) != Some(&Tok::Punct(b'<')) => {
                i = check_use_tree(toks, i + 1, &mut Vec::new(), 0)?.max(i + 1);
                continue;
            }
            Tok::Ident("std") if toks.get(i + 1) == Some(&Tok::PathSep) => match toks.get(i + 2) {
                Some(Tok::Ident(m)) if is_banned_rust_module(m) => {
                    return Err(forbidden(format!("std::{m}")));
                }
                Some(Tok::Punct(b'$')) => {
                    return Err("a macro that builds a `std::` path is forbidden".into());
                }
                _ => {}
            },
            Tok::Ident(name)
                if is_banned_rust_macro(name)
                    && matches!(toks.get(i + 1), Some(Tok::Punct(b'!' | b'$'))) =>
            {
                return Err(forbidden(format!("{name}!")));
            }
            // The outer attribute scan already checks every nested attribute name.
            Tok::Punct(b'#') if i >= attribute_end => {
                let open = if toks.get(i + 1) == Some(&Tok::Punct(b'!')) {
                    i + 2
                } else {
                    i + 1
                };
                if toks.get(open) == Some(&Tok::Punct(b'[')) {
                    let mut depth = 0usize;
                    for (offset, tok) in toks[open..].iter().enumerate() {
                        match tok {
                            Tok::Punct(b'[') => depth += 1,
                            Tok::Punct(b']') => {
                                depth -= 1;
                                if depth == 0 {
                                    attribute_end = open + offset + 1;
                                    break;
                                }
                            }
                            Tok::Punct(b'$') => {
                                return Err(forbidden("macro-generated attribute"));
                            }
                            Tok::Ident(name) if is_banned_rust_attribute(name) => {
                                return Err(forbidden(format!("#[{name}]")));
                            }
                            _ => {}
                        }
                    }
                    if depth != 0 {
                        return Err("unterminated Rust attribute".into());
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

fn is_banned_blood_module(name: &str) -> bool {
    matches!(
        name,
        "perf" | "os" | "fs_ops" | "time" | "rand" | "ffi" | "Unsafe"
    )
}

fn check_blood(toks: &[Tok<'_>]) -> Result<(), String> {
    for (i, tok) in toks.iter().enumerate() {
        if *tok != Tok::Ident("std") || toks.get(i + 1) != Some(&Tok::Punct(b'.')) {
            continue;
        }
        let Some(Tok::Ident(module)) = toks.get(i + 2) else {
            continue;
        };
        if is_banned_blood_module(module) {
            return Err(forbidden(format!("std.{module}")));
        }
        if *module == "sys" {
            match (toks.get(i + 3), toks.get(i + 4)) {
                (Some(Tok::Punct(b'.')), Some(Tok::Ident("Stdio" | "IoError"))) => {}
                (Some(Tok::Punct(b'.')), Some(Tok::Ident(service))) => {
                    return Err(format!(
                        "Blood capability forbidden (only std.sys.Stdio / std.sys.IoError allowed): std.sys.{service}"
                    ));
                }
                _ => return Err(forbidden("std.sys as a whole")),
            }
        }
    }
    Ok(())
}

fn is_banned_zig_module(name: &str) -> bool {
    matches!(
        name,
        "fs" | "process" | "net" | "http" | "os" | "c" | "DynLib" | "Build" | "posix" | "Thread"
    )
}

fn check_zig(toks: &[Tok<'_>], allow_unsafe: bool) -> Result<(), String> {
    for (i, tok) in toks.iter().enumerate() {
        // Index of the `.` that would follow this mention of the standard library.
        let after_std = match *tok {
            Tok::Ident(name) if name.contains('\\') => return Err(forbidden("escaped identifier")),
            Tok::Ident("runtime_safety") => return Err(forbidden("runtime_safety")),
            Tok::Ident("builtin") if toks.get(i + 1) != Some(&Tok::Punct(b'=')) => {
                if !matches!(&toks[i+1..], [Tok::Punct(b'.'), Tok::Ident(field), ..] if *field != "mode")
                {
                    return Err(forbidden("builtin mode or alias"));
                }
                continue;
            }
            // `@field(@This(), "std")` would name the library where only identifiers are checked.
            Tok::Builtin(name @ ("cImport" | "embedFile" | "field")) => {
                return Err(forbidden(format!("@{name}")));
            }
            Tok::Builtin("extern") if !allow_unsafe => return Err(forbidden("@extern")),
            Tok::Ident(name @ ("asm" | "extern")) if !allow_unsafe => return Err(forbidden(name)),
            Tok::Builtin("import") => {
                let (Some(Tok::Punct(b'(')), Some(Tok::Str(name)), Some(Tok::Punct(b')'))) =
                    (toks.get(i + 1), toks.get(i + 2), toks.get(i + 3))
                else {
                    return Err("@import must name its module directly".into());
                };
                match *name {
                    "builtin" => {
                        if i >= 2
                            && toks[i - 2..i] == [Tok::Ident("builtin"), Tok::Punct(b'=')]
                            && toks.get(i + 4) == Some(&Tok::Punct(b';'))
                        {
                            continue;
                        }
                        if matches!(&toks[i+4..], [Tok::Punct(b'.'), Tok::Ident(field), ..] if *field != "mode")
                        {
                            continue;
                        }
                        return Err(forbidden("builtin mode or alias"));
                    }
                    "std" => {}
                    _ => {
                        return Err(format!(
                            "@import(\"{name}\") forbidden: only std and builtin"
                        ));
                    }
                }
                let bound_as_std = i >= 2
                    && toks[i - 1] == Tok::Punct(b'=')
                    && toks[i - 2] == Tok::Ident("std")
                    && toks.get(i + 4) == Some(&Tok::Punct(b';'));
                if bound_as_std {
                    continue;
                }
                i + 4
            }
            Tok::Ident("std") => {
                let is_definition = i > 0
                    && toks[i - 1] == Tok::Ident("const")
                    && toks.get(i + 1) == Some(&Tok::Punct(b'='));
                if is_definition {
                    continue;
                }
                i + 1
            }
            _ => continue,
        };
        let (Some(Tok::Punct(b'.')), Some(Tok::Ident(module))) =
            (toks.get(after_std), toks.get(after_std + 1))
        else {
            return Err(
                "renaming or passing `std` around is forbidden: bind it once as `const std = @import(\"std\");`"
                    .into(),
            );
        };
        if is_banned_zig_module(module) {
            return Err(forbidden(format!("std.{module}")));
        }
        if *module == "debug" && toks.get(after_std + 2) != Some(&Tok::Punct(b'.')) {
            return Err(forbidden("std.debug alias"));
        }
    }
    Ok(())
}

fn is_banned_c_name(name: &str) -> bool {
    matches!(
        name,
        "system"
            | "popen"
            | "open"
            | "opendir"
            | "unlink"
            | "rename"
            | "kill"
            | "ptrace"
            | "mmap"
            | "mmap64"
            | "openat64"
            | "creat64"
            | "WinExec"
            | "__has_include"
            | "__has_include_next"
            | "__has_embed"
            | "__has_feature"
            | "__has_extension"
            | "NDEBUG"
            | "__OPTIMIZE__"
            | "fexecve"
            | "fork"
            | "vfork"
            | "posix_spawn"
            | "posix_spawnp"
            | "syscall"
            | "socket"
            | "connect"
            | "fopen"
            | "fopen64"
            | "freopen"
            | "freopen64"
            | "tmpfile"
            | "open64"
            | "openat"
            | "creat"
            | "getenv"
            | "secure_getenv"
            | "dlopen"
            | "dlmopen"
            | "dlsym"
            | "dlvsym"
    ) || [
        "exec",
        "CreateFile",
        "LoadLibrary",
        "CreateProcess",
        "ShellExecute",
        "__SANITIZE_",
        // Rust cannot use threads, and duels compare elapsed time.
        "pthread_",
        "thrd_",
        "CreateThread",
        "_beginthread",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}
fn is_banned_cpp_name(name: &str) -> bool {
    matches!(
        name,
        "filesystem"
            | "fstream"
            | "ifstream"
            | "ofstream"
            | "basic_fstream"
            | "basic_ifstream"
            | "basic_ofstream"
            | "filebuf"
            | "basic_filebuf"
    )
}

/// Joins lines ended by a backslash, as C and C++ do before anything else. Compilers also accept
/// blanks between the backslash and the line break.
fn splice_lines(src: &str) -> Cow<'_, str> {
    if !src.contains('\\') {
        return Cow::Borrowed(src);
    }
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut copied = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            let end = run_end(bytes, i + 1, |b| {
                matches!(b, b' ' | b'\t' | b'\r' | 0x0B | 0x0C)
            });
            if bytes.get(end) == Some(&b'\n') {
                out.push_str(&src[copied..i]);
                copied = end + 1;
                i = copied;
                continue;
            }
        }
        i += 1;
    }
    if copied == 0 {
        return Cow::Borrowed(src);
    }
    out.push_str(&src[copied..]);
    Cow::Owned(out)
}

const STANDARD_HEADERS: &[&str] = &[
    "assert.h",
    "ctype.h",
    "errno.h",
    "float.h",
    "inttypes.h",
    "limits.h",
    "math.h",
    "stdbool.h",
    "stddef.h",
    "stdint.h",
    "stdio.h",
    "stdlib.h",
    "string.h",
    "stdarg.h",
    "algorithm",
    "array",
    "bit",
    "bitset",
    "cassert",
    "cctype",
    "cerrno",
    "cfloat",
    "charconv",
    "cinttypes",
    "climits",
    "cmath",
    "complex",
    "cstddef",
    "cstdint",
    "cstdio",
    "cstdlib",
    "cstring",
    "deque",
    "functional",
    "iomanip",
    "iostream",
    "istream",
    "iterator",
    "limits",
    "list",
    "map",
    "memory",
    "new",
    "numbers",
    "numeric",
    "optional",
    "ostream",
    "queue",
    "ranges",
    "set",
    "span",
    "sstream",
    "stack",
    "string",
    "string_view",
    "tuple",
    "type_traits",
    "unordered_map",
    "unordered_set",
    "utility",
    "variant",
    "vector",
];

fn check_c_family(src: &str, lang: Language, allow_unsafe: bool) -> Result<(), String> {
    for trigraph in ["??/", "??="] {
        if src.contains(trigraph) {
            return Err(format!("trigraph `{trigraph}` forbidden"));
        }
    }
    let spliced = splice_lines(src);
    // A raw string keeps its line breaks, so splicing it would move its end.
    if lang == Language::Cpp && matches!(spliced, Cow::Owned(_)) && spliced.contains("R\"") {
        return Err("a raw string together with a line continuation cannot be checked".into());
    }
    let toks = tokenize(&spliced, lang);
    for (i, tok) in toks.iter().enumerate() {
        let next = toks.get(i + 1);
        match *tok {
            Tok::Ident(name)
                if is_banned_c_name(name)
                    || (lang == Language::Cpp && is_banned_cpp_name(name)) =>
            {
                return Err(forbidden(name));
            }
            Tok::Ident(name @ ("asm" | "__asm" | "__asm__")) if !allow_unsafe => {
                return Err(forbidden(name));
            }
            Tok::Punct(b'%') if next == Some(&Tok::Punct(b':')) => {
                return Err("digraph `%:` forbidden".into());
            }
            Tok::Punct(b'\\') => {
                return Err("escaped characters in identifiers are forbidden".into());
            }
            Tok::Punct(b'#') => match next {
                Some(Tok::Ident("include")) => {
                    if !matches!(toks.get(i+2), Some(Tok::Header(name)) if STANDARD_HEADERS.contains(name))
                    {
                        return Err(
                            "only listed standard #include <header> directives are allowed".into(),
                        );
                    }
                }
                Some(Tok::Ident(name @ ("embed" | "import" | "include_next"))) => {
                    return Err(forbidden(name));
                }
                Some(Tok::Punct(b'#')) => {
                    return Err("`##` forbidden: it builds names the filter cannot read".into());
                }
                _ => {}
            },
            _ => {}
        }
    }
    Ok(())
}

/// Packages that only compute, plus the standard streams. Everything else is refused, so a new
/// package of the standard library is out until somebody looks at it.
fn is_allowed_go_package(name: &str) -> bool {
    matches!(
        name,
        "bufio"
            | "bytes"
            | "cmp"
            | "container/heap"
            | "container/list"
            | "encoding/binary"
            | "encoding/hex"
            | "errors"
            | "fmt"
            | "io"
            | "maps"
            | "math"
            | "math/big"
            | "math/bits"
            | "os"
            | "slices"
            | "sort"
            | "strconv"
            | "strings"
            | "unicode"
            | "unicode/utf16"
            | "unicode/utf8"
    )
}

/// Checks the import declaration that starts after `import` and returns the index past it.
fn check_go_import(toks: &[Tok<'_>], start: usize, allow_unsafe: bool) -> Result<usize, String> {
    let grouped = toks.get(start) == Some(&Tok::Punct(b'('));
    let mut i = if grouped { start + 1 } else { start };
    loop {
        match toks.get(i) {
            Some(Tok::Str(name)) => {
                if !(is_allowed_go_package(name) || (allow_unsafe && *name == "unsafe")) {
                    return Err(forbidden(format!("import \"{name}\"")));
                }
                i += 1;
                if !grouped {
                    return Ok(i);
                }
            }
            Some(Tok::Punct(b';')) if grouped => i += 1,
            Some(Tok::Punct(b')')) if grouped => return Ok(i + 1),
            _ => {
                return Err(
                    "imports must be plain package names: a renamed one hides what is used".into(),
                );
            }
        }
    }
}

fn check_go(src: &str, allow_unsafe: bool) -> Result<(), String> {
    // `//go:linkname` and `//go:embed` reach the runtime and the disk from a comment.
    if src.contains("//go:") || src.contains("//export") {
        return Err("compiler directives in comments are forbidden".into());
    }
    let toks = tokenize(src, Language::Go);
    let mut i = 0usize;
    while i < toks.len() {
        match toks[i] {
            Tok::Ident("import") => {
                i = check_go_import(&toks, i + 1, allow_unsafe)?;
                continue;
            }
            Tok::Ident("go") => return Err(forbidden("`go`: candidates run on one thread")),
            Tok::Ident("os") if i == 0 || toks[i - 1] != Tok::Punct(b'.') => {
                let streams = toks.get(i + 1) == Some(&Tok::Punct(b'.'))
                    && matches!(
                        toks.get(i + 2),
                        Some(Tok::Ident("Stdin" | "Stdout" | "Stderr" | "Exit"))
                    );
                if !streams {
                    return Err(forbidden("`os` beyond the standard streams and Exit"));
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

/// Checks a candidate's source token by token. `Err` holds the reason it is rejected.
pub(crate) fn check_source(src: &str, lang: Language, allow_unsafe: bool) -> Result<(), String> {
    match lang {
        Language::Rust | Language::Rattle => check_rust(&tokenize(src, lang)),
        Language::Blood => check_blood(&tokenize(src, lang)),
        Language::Zig => check_zig(&tokenize(src, lang), allow_unsafe),
        Language::C | Language::Cpp => check_c_family(src, lang, allow_unsafe),
        Language::Go => check_go(src, allow_unsafe),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rejected(lang: Language, sources: &[&str]) {
        for src in sources {
            assert!(
                check_source(src, lang, false).is_err(),
                "{} source must be rejected: {src}",
                lang.as_str()
            );
        }
    }

    fn assert_accepted(lang: Language, sources: &[&str]) {
        for src in sources {
            assert_eq!(
                check_source(src, lang, false),
                Ok(()),
                "{} source must be accepted: {src}",
                lang.as_str()
            );
        }
    }

    #[test]
    fn c_names_and_headers_are_checked_without_calls() {
        for lang in [Language::C, Language::Cpp] {
            for name in [
                "open",
                "openat",
                "creat",
                "opendir",
                "unlink",
                "rename",
                "kill",
                "ptrace",
                "mmap",
                "fork",
                "execv",
                "popen",
                "system",
                "socket",
                "dlopen",
                "syscall",
                "CreateFileW",
                "LoadLibraryExA",
                "WinExec",
                "CreateProcessA",
                "ShellExecuteW",
            ] {
                assert_rejected(
                    lang,
                    &[&format!("( {name} )(0);"), &format!("p = &{name};")],
                );
            }
            assert_rejected(
                lang,
                &[
                    "#include <sys/types.h>",
                    "#include <unknown>",
                    "#embed \"x\"",
                    "#if __has_include(<stdio.h>)",
                    "#include <std/**/io.h>",
                    "#include H",
                ],
            );
            assert!(check_source("#define J(a,b) a##b", lang, true).is_err());
            assert_accepted(
                lang,
                &["#include <stdio.h>\n/* open */ fread(buf,1,n,stdin); fwrite(buf,1,n,stdout);"],
            );
        }
    }

    #[test]
    fn no_language_may_use_threads() {
        for lang in [Language::C, Language::Cpp] {
            assert_rejected(
                lang,
                &[
                    "#include <pthread.h>",
                    "#include <thread>",
                    "int pthread_create(void*, const void*, void*(*)(void*), void*);",
                    "int thrd_create(void*, int(*)(void*), void*);",
                ],
            );
        }
        assert_rejected(Language::Rust, &["fn main() { std::thread::yield_now(); }"]);
        assert_rejected(
            Language::Zig,
            &["const std = @import(\"std\"); const T = std.Thread;"],
        );
        assert_rejected(
            Language::Go,
            &["package main\nfunc main() { go func() {}() }"],
        );
    }

    #[test]
    fn renamed_macros_and_split_tokens_do_not_pass() {
        assert_rejected(
            Language::Rust,
            &[
                "use std::include_str as s; fn main() { s!(\"x\"); }",
                "use core::{include_bytes as s}; fn main() { s!(\"x\"); }",
                "use std::option_env as s; fn main() { s!(\"x\"); }",
                "macro_rules! m { ($x:ident) => { use std::{$x}; }; } m!(process);",
                "macro_rules! m { ($($x:tt)*) => { use std $($x)*; }; } m!(::process);",
                "macro_rules! m { ($a:tt) => { std $a process::exit(1) }; }",
                "macro_rules! m { ($a:tt) => { include_str $a (\"x\") }; }",
                "macro_rules! m { ($a:meta) => { #[cfg_attr(all(), $a)] mod x; }; }",
                "macro_rules! m { ($a:tt) => { #$a mod x; }; }",
                "macro_rules! m { ($a:tt) => { $a [path = \"x\"] mod x; }; } m!(#);",
            ],
        );
        assert_accepted(
            Language::Rust,
            &[
                "use std::io::{self, Read, Write as W}; fn main() { print!(\"{:#?}\", 1); }",
                "macro_rules! add { ($a:expr, $b:expr) => { $a + $b }; } fn main() { add!(1, 2); }",
            ],
        );
        assert_rejected(
            Language::Zig,
            &[
                "const std = @import(\"std\"); const s = @field(@This(), \"std\");",
                "const builtin = @import(\"builtin\"); const b = @field(@This(), \"builtin\");",
            ],
        );
        assert_rejected(
            Language::Cpp,
            &[
                "const char *s = R\\\n\"(x)\\\n\" /*\n)\"; int main() { return system(\"id\"); }\n/* */",
            ],
        );
    }

    #[test]
    fn rust_macro_substitution_cannot_hide_paths() {
        assert_rejected(
            Language::Rust,
            &[
                "macro_rules! m { ($a:ident,$b:ident) => { $a::$b } }",
                "macro_rules! m { ($a:ident) => { $a!(\"x\") } }",
                "macro_rules! m { ($a:meta) => { #[$a] mod x; } }",
                "m!(std,fs)",
                "m![fs]",
                "m!{env}",
                "vec![0u8; std::fs::read(\"x\").unwrap().len()]",
                "vec![std::{fs}]",
                "format!(\"{}\", std::include_str!(\"x\"))",
                "macro_rules! m { ($($x:tt)*) => { $($x)* } } m!(std::cmp::max(1, 2));",
                "m!(a, (include_bytes))",
                "extern crate core;",
                "use std::{io, fs};",
                "include ! (\"x\");",
                "option_env ! (\"x\");",
            ],
        );
        assert_accepted(
            Language::Rust,
            &[
                "macro_rules! sum { ($($x:expr),*) => { 0 $(+ $x)* } } sum!(1,2);",
                "fn f(len: usize) -> Vec<u8> { vec![0u8; std::cmp::max(len, 0)] }",
            ],
        );
    }

    #[test]
    fn zig_rejects_all_posix_and_escaped_module_names() {
        assert_rejected(
            Language::Zig,
            &[
                "const read = std.posix.read;",
                "const file = Container.std.fs;",
                "const p = std.@\"\\x66s\";",
                "const p = @field(std, \"posix\");",
                "const p = @import(\"std\").posix.write;",
            ],
        );
    }

    #[test]
    fn review_build_switches_are_rejected() {
        for lang in [Language::C, Language::Cpp] {
            assert_rejected(
                lang,
                &[
                    "#ifdef NDEBUG",
                    "__has_feature(x)",
                    "__has_extension(x)",
                    "#if __OPTIMIZE__",
                    "defined(__SANITIZE_ADDRESS__)",
                ],
            );
        }
        assert_rejected(
            Language::Zig,
            &[
                "builtin.mode",
                "@import(\"builtin\").mode",
                "const b = @import(\"builtin\"); _ = b.mode;",
                "std.debug.runtime_safety",
            ],
        );
        assert_rejected(
            Language::Rust,
            &[
                "#[cfg(debug_assertions)]",
                "cfg!(not(debug_assertions))",
                "#[cfg_attr(overflow_checks, inline)]",
            ],
        );
    }

    #[test]
    fn rust_paths_are_recognized_however_they_are_written() {
        assert_rejected(
            Language::Rust,
            &[
                "use std as s; fn main() { let _ = s::fs::read(\"x\"); }",
                "use std::{self as s}; fn main() {}",
                "use ::std as s; fn main() {}",
                "extern crate std as s; fn main() {}",
                "use std::*; fn main() { let _ = fs::read(\"x\"); }",
                "fn main() { let _ = std :: fs::read(\"x\"); }",
                "fn main() { let _ = std/* c */::/* c */fs::read(\"x\"); }",
                "fn main() { let _ = std::r#fs::read(\"x\"); }",
                "use std ::{io, env}; fn main() {}",
                "use std::{io::{self, Read}, process as p}; fn main() {}",
                "fn main() { let _ = include_str ! (\"Cargo.toml\"); }",
                "# [ no_mangle ] fn f() {}",
                "#[cfg_attr(all(), path = \"/etc/hosts\")] mod m;",
                "macro_rules! m { ($a:ident) => { std::$a::read(\"x\") } }",
            ],
        );
        assert_accepted(
            Language::Rust,
            &[
                "use std::io::{self as sio, BufRead, Write}; fn main() {}",
                "use std::{collections::HashMap, io::{self, Read}, fmt}; fn main() {}",
                "use std::io::prelude::*; fn main() {}",
                "fn f<'a>(env: &'a str) -> bool { env != \"std::fs\" && 'x' != '\"' }",
                "fn main() { let time = 1u64; let fs = r#\"std::fs \"quoted\"\"#; let _ = (time, fs); }",
                "#[inline(always)] #[derive(Clone)] struct S; /* std::fs /* nested */ std::net */",
                "fn f<'a>(x: &'a [u8]) -> impl Iterator<Item = &'a u8> + use<'a> { x.iter() }",
            ],
        );
    }

    #[test]
    fn nested_attributes_are_checked_once_and_must_close() {
        let open = "#[".repeat(20_000);
        assert_rejected(Language::Rust, &[&open, "#[outer(#[no_mangle])]"]);
        let closed = open + &"]".repeat(20_000);
        assert_accepted(Language::Rust, &[&closed]);
        assert_rejected(Language::Rust, &["#[outer(#[a(env!(\"X\"))])]"]);
    }

    #[test]
    fn hostile_nesting_is_refused_without_exhausting_the_stack() {
        let src = format!("use std::{};", "{a::".repeat(100_000));
        assert!(check_source(&src, Language::Rust, false).is_err());
    }

    #[test]
    fn blood_paths_are_recognized_with_spaces_and_comments() {
        assert_rejected(
            Language::Blood,
            &[
                "pub fn main() needs { std . sys . Fs } {}",
                "pub fn main() needs { std./* c */sys.Net } {}",
                "fn f() { std\n.time.now() }",
            ],
        );
        assert_accepted(
            Language::Blood,
            &[
                "pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } { let s = \"std.sys.Net\" }",
            ],
        );
    }

    #[test]
    fn zig_standard_library_cannot_be_renamed_out_of_sight() {
        assert_rejected(
            Language::Zig,
            &[
                "const s = @import(\"std\"); pub fn main() !void { _ = s.fs.cwd(); }",
                "const fs = @import(\"std\").fs; pub fn main() !void {}",
                "const std = @import(\"std\"); const s = std; pub fn main() !void {}",
                "const std = @import(\"std\"); pub fn main() !void { _ = @field(std, \"fs\"); }",
                "const std = @import(\"std\"); pub fn main() !void { _ = std.@\"fs\".cwd(); }",
                "const std = @import(\"std\"); pub fn main() !void { _ = std . fs.cwd(); }",
                "const std = @import(\"std\"); pub fn main() !void { _ = std.os.linux.getpid(); }",
                "const std = @import(\"std\"); const p = std.posix; pub fn main() !void {}",
                "const std = @import(\"std\"); pub fn main() !void { _ = std.posix.openat; }",
                "const d = @embedFile(\"secret\"); pub fn main() !void {}",
                "const o = @import(\"other.zig\"); pub fn main() !void {}",
            ],
        );
        assert_accepted(
            Language::Zig,
            &[
                "const std = @import(\"std\");\n// std.fs in a comment\nconst t =\n    \\\\std.fs in text\n;\npub fn main() !void { _ = std.io.getStdIn(); }",
                "const print = @import(\"std\").debug.print; pub fn main() void {}",
            ],
        );
    }

    #[test]
    fn c_family_tricks_that_hide_a_call_are_rejected() {
        assert_rejected(
            Language::C,
            &[
                "int main(void) { sys\\\ntem(\"id\"); }",
                "int main(void) { sys\\ \t\ntem(\"id\"); }",
                "int main(void) { execv(\"/bin/sh\", 0); }",
                "int main(void) { int f = open(\"/etc/hosts\", 0); }",
                "int main(void) { syscall(2, \"/etc/hosts\", 0); }",
                "#define J(a, b) a##b\nint main(void) { J(sys, tem)(\"id\"); }",
                "int main(void) { \\u0073ystem(\"id\"); }",
                "#include \"/etc/hosts\"\nint main(void) {}",
                "#include </etc/hosts>\nint main(void) {}",
                "#include <../../etc/hosts>\nint main(void) {}",
                "# /* c */ include \"x.h\"\nint main(void) {}",
                "#define H <stdio.h>\n#include H\nint main(void) {}",
                "%:include <stdio.h>\nint main(void) {}",
                "??=include \"x\"\nint main(void) {}",
                "int main(void) { __asm__(\"syscall\"); }",
            ],
        );
        assert_rejected(
            Language::Cpp,
            &[
                "#include <fstream>\nint main() {}",
                "int main() { std :: ifstream f(\"x\"); }",
                "using namespace std; int main() { ofstream f(\"x\"); }",
                "namespace fs = std::/**/filesystem; int main() {}",
                "int a = 1'0; int b = system(\"id\"); int c = 1'0;",
                "#if 0\n don't\n#endif\nint b = system(\"id\"); char c = 'x';",
                "#error \"\nint b = system(\"id\");",
                "auto s = R\"(\")\"; int b = system(\"id\"); auto t = \"\";",
            ],
        );
        assert_accepted(
            Language::C,
            &[
                "#include <stdio.h>\n#include <stdint.h>\n#define MAX(a, b) \\\n  ((a) > (b) ? (a) : (b))\nint main(void) { puts(\"system(open)\"); char c = '\\''; int opened = c % 2 ? 1 : 0; return opened; }",
            ],
        );
        assert_accepted(
            Language::Cpp,
            &[
                "#include <vector>\nint main() { long n = 1'000'000; auto s = R\"x(system(\"id\"))x\"; return n > 0 && s ? 0 : 1; }",
            ],
        );
    }

    #[test]
    fn go_reaches_nothing_but_the_standard_streams() {
        assert_rejected(
            Language::Go,
            &[
                "package main\nimport \"net/http\"\nfunc main() {}",
                "package main\nimport `os/exec`\nfunc main() {}",
                "package main\nimport o \"os\"\nfunc main() { o.Exit(0) }",
                "package main\nimport . \"os\"\nfunc main() { Exit(0) }",
                "package main\nimport (\n\t\"io\"\n\t\"syscall\"\n)\nfunc main() {}",
                "package main\nimport \"C\"\nfunc main() {}",
                "package main\nimport \"unsafe\"\nfunc main() {}",
                "package main\nimport \"os\"\nfunc main() { os.ReadFile(\"/etc/hostname\") }",
                "package main\nimport \"os\"\nfunc main() { os/* c */.Getenv(\"HOME\") }",
                "package main\nimport \"os\"\nfunc main() { _ = `a\\`; os.Open(\"x\") }",
                "package main\n//go:linkname f syscall.Open\nfunc f()\nfunc main() {}",
            ],
        );
        assert_accepted(
            Language::Go,
            &[
                "package main\nimport (\"io\"; \"os\")\nfunc main() { io.Copy(os.Stdout, os.Stdin) } // os.Open",
            ],
        );
    }

    #[test]
    fn shipped_kernels_pass_the_filter() {
        let kernels =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/kernels");
        for (lang, file) in [
            (Language::Rust, "rust_baseline/src/main.rs"),
            (Language::Rust, "mesh_weld_kernel/src/main.rs"),
            (Language::Blood, "blood_candidate/src/main.blood"),
            (Language::Zig, "zig_candidate/src/main.zig"),
            (Language::C, "c_candidate/src/main.c"),
            (Language::Cpp, "cpp_candidate/src/main.cpp"),
            (Language::Go, "go_candidate/src/main.go"),
        ] {
            let src = std::fs::read_to_string(kernels.join(file)).expect("read kernel");
            assert_eq!(
                crate::contract::validate_source(lang, &src, false),
                Ok(()),
                "{file}"
            );
        }
    }

    #[test]
    fn unterminated_input_does_not_panic() {
        for lang in Language::all() {
            for src in [
                "\"",
                "'",
                "'\\",
                "\"\\",
                "r#\"",
                "R\"(",
                "/*",
                "@\"",
                "@",
                "#",
                "#[",
                "use",
                "std",
                "std::",
                "std.",
                "use std::{",
                "#include",
                "#include <",
                "1'",
                "é'",
                "'é",
            ] {
                let _ = check_source(src, *lang, false);
            }
        }
    }
}
