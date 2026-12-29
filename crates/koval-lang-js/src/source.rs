#![forbid(unsafe_code)]

//! What can be known about a JavaScript kernel without running it: whether it stays a pure
//! function, and how hard it is to read compared with the original.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok<'a> {
    Ident(&'a str),
    Punct(u8),
    /// Strings, template text, numbers and regular expressions.
    Literal,
}

struct Lexed<'a> {
    toks: Vec<Tok<'a>>,
    /// Lines that hold code, not only blanks or comments.
    code_lines: usize,
    longest_line: usize,
    /// A `/` that only a full parser can tell between a division and a regular expression.
    ambiguous_slash: bool,
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

/// A `/` starts a regular expression where a value is expected, and divides after one.
fn regex_can_start(toks: &[Tok<'_>]) -> bool {
    use Tok::Punct;
    match toks.last() {
        // `a.return` is a property and `1.` a number, but `...` expects a value.
        _ if matches!(toks, [.., Punct(b'.'), Punct(b'.'), Punct(b'.')]) => true,
        Some(Punct(b'.')) => false,
        Some(Tok::Ident(_)) if is_property(toks) => false,
        None => true,
        Some(Tok::Literal) => false,
        Some(Tok::Punct(p)) => !matches!(p, b')' | b']' | b'}'),
        Some(Tok::Ident(word)) => matches!(
            *word,
            "return"
                | "typeof"
                | "case"
                | "in"
                | "default"
                | "extends"
                | "break"
                | "continue"
                | "delete"
                | "void"
                | "throw"
                | "new"
                | "else"
                | "do"
                | "instanceof"
                | "yield"
                | "await"
        ),
    }
}

/// Whether the last word follows a dot, as in `a.of`. In `...of` it is a value.
fn is_property(toks: &[Tok<'_>]) -> bool {
    use Tok::Punct;
    matches!(toks, [.., Punct(b'.' | b'#'), _])
        && !matches!(toks, [.., Punct(b'.'), Punct(b'.'), Punct(b'.'), _])
}

/// `of` is also a valid name, `}` closes blocks and objects, and `++` goes before or after a value.
fn slash_is_ambiguous(toks: &[Tok<'_>]) -> bool {
    use Tok::Punct;
    match toks {
        [.., Tok::Ident("of")] => !is_property(toks),
        [.., Punct(b'}')] | [.., Punct(b'+'), Punct(b'+')] | [.., Punct(b'-'), Punct(b'-')] => true,
        _ => false,
    }
}

fn regex_end(bytes: &[u8], open: usize) -> usize {
    let mut i = open + 1;
    let mut in_class = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => return i,
            b'\\' => i += 1,
            b'[' => in_class = true,
            b']' => in_class = false,
            b'/' if !in_class => {
                i += 1;
                while i < bytes.len() && is_ident(bytes[i]) {
                    i += 1;
                }
                return i;
            }
            _ => {}
        }
        i += 1;
    }
    bytes.len()
}

/// Reads template text from `i`. Returns where it stopped and whether a `${` opened there.
fn template_text_end(bytes: &[u8], mut i: usize) -> (usize, bool) {
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 1,
            b'`' => return (i + 1, false),
            b'$' if bytes.get(i + 1) == Some(&b'{') => return (i + 2, true),
            _ => {}
        }
        i += 1;
    }
    (bytes.len(), false)
}

fn lex(src: &str) -> Lexed<'_> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut toks: Vec<Tok<'_>> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    // Brace depth inside each open `${ }`; its own `}` goes back to template text.
    let mut templates: Vec<usize> = Vec::new();
    let mut control_parens = Vec::new();
    let mut after_condition = false;
    let mut ambiguous_slash = false;
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        let start = i;
        let tok = match b {
            b if b.is_ascii_whitespace() => {
                i += 1;
                continue;
            }
            b'/' if next == Some(b'/') => {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'/' if next == Some(b'*') => {
                i = src[i + 2..].find("*/").map_or(n, |e| i + 2 + e + 2);
                continue;
            }
            b'/' if after_condition || regex_can_start(&toks) => {
                ambiguous_slash |= slash_is_ambiguous(&toks);
                i = regex_end(bytes, i);
                Tok::Literal
            }
            b'"' | b'\'' => {
                i += 1;
                while i < n && bytes[i] != b && bytes[i] != b'\n' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
                i = (i + 1).min(n);
                Tok::Literal
            }
            b'`' => {
                let (end, open) = template_text_end(bytes, i + 1);
                i = end;
                if open {
                    templates.push(0);
                }
                Tok::Literal
            }
            b'}' if templates.last() == Some(&0) => {
                templates.pop();
                let (end, open) = template_text_end(bytes, i + 1);
                i = end;
                if open {
                    templates.push(0);
                }
                Tok::Literal
            }
            b if is_ident(b) => {
                while i < n && is_ident(bytes[i]) {
                    i += 1;
                }
                if b.is_ascii_digit() {
                    Tok::Literal
                } else {
                    Tok::Ident(src.get(start..i).unwrap_or(""))
                }
            }
            _ => {
                if let Some(depth) = templates.last_mut() {
                    match b {
                        b'{' => *depth += 1,
                        b'}' => *depth -= 1,
                        _ => {}
                    }
                }
                ambiguous_slash |= b == b'/' && slash_is_ambiguous(&toks);
                i += 1;
                Tok::Punct(b)
            }
        };
        after_condition = match tok {
            Tok::Punct(b'(') => {
                let control = matches!(toks.last(), Some(Tok::Ident("if" | "while" | "for")))
                    && !matches!(toks.as_slice(), [.., Tok::Punct(b'.' | b'#'), _]);
                control_parens.push(control);
                false
            }
            Tok::Punct(b')') => control_parens.pop().unwrap_or(false),
            _ => false,
        };
        toks.push(tok);
        starts.push(start);
    }

    let mut code_lines = 0usize;
    let mut longest_line = 0usize;
    let mut offset = 0usize;
    let mut starts = starts.into_iter().peekable();
    for line in src.split_inclusive('\n') {
        offset += line.len();
        let mut has_code = false;
        while starts.next_if(|&s| s < offset).is_some() {
            has_code = true;
        }
        if has_code {
            code_lines += 1;
            longest_line = longest_line.max(line.trim_end().chars().count());
        }
    }
    Lexed {
        toks,
        code_lines,
        longest_line,
        ambiguous_slash,
    }
}

/// Names that let a function depend on something other than its arguments, or reach outside.
const BANNED_GLOBALS: [&str; 41] = [
    "import",
    "require",
    "module",
    "exports",
    "process",
    "globalThis",
    "global",
    "window",
    "self",
    "document",
    "navigator",
    "location",
    "localStorage",
    "sessionStorage",
    "indexedDB",
    "eval",
    "Function",
    "fetch",
    "XMLHttpRequest",
    "WebSocket",
    "EventSource",
    "Worker",
    "SharedWorker",
    "SharedArrayBuffer",
    "Atomics",
    "WebAssembly",
    "performance",
    "Date",
    "setTimeout",
    "setInterval",
    "setImmediate",
    "queueMicrotask",
    "requestAnimationFrame",
    "requestIdleCallback",
    "console",
    "crypto",
    "Buffer",
    "gc",
    "debugger",
    "alert",
    "with",
];

/// Rejects kernels that are not pure, single-file, synchronous functions.
pub(crate) fn check_js_source(src: &str) -> Result<(), String> {
    // JavaScript also ends a line, and with it a comment, at these.
    let other_line_end = ['\u{2028}', '\u{2029}'];
    if src.contains(other_line_end) || src.replace("\r\n", "\n").contains('\r') {
        return Err("lines must end in LF or CRLF".into());
    }
    if src.starts_with("#!") {
        return Err("a kernel is not a script: remove the `#!` line".into());
    }
    let Lexed {
        toks,
        ambiguous_slash,
        ..
    } = lex(src);
    if ambiguous_slash {
        return Err(
            "a `/` right after `of`, `}`, `++` or `--` can be read in two ways: add parentheses"
                .into(),
        );
    }
    let mut has_default_export = false;
    for (i, tok) in toks.iter().enumerate() {
        let prev = i.checked_sub(1).map(|p| toks[p]);
        let after_dot = prev == Some(Tok::Punct(b'.'));
        match *tok {
            Tok::Punct(b'\\') => {
                return Err("escaped characters in identifiers are forbidden".into());
            }
            Tok::Ident("default") if prev == Some(Tok::Ident("export")) => {
                has_default_export = true;
            }
            Tok::Ident("await") | Tok::Ident("async") if !after_dot => {
                return Err("a kernel must be synchronous".into());
            }
            Tok::Ident("random") if after_dot && i >= 2 && toks[i - 2] == Tok::Ident("Math") => {
                return Err(
                    "Math.random is forbidden: results must not change between runs".into(),
                );
            }
            Tok::Ident(name @ ("constructor" | "__proto__")) if after_dot => {
                return Err(format!("`.{name}` is forbidden"));
            }
            Tok::Ident(name) if BANNED_GLOBALS.contains(&name) => {
                // `...self` spreads a variable; `a.self` and `{ self: 1 }` only use the word.
                let spread = after_dot && i >= 2 && toks[i - 2] == Tok::Punct(b'.');
                let is_key = toks.get(i + 1) == Some(&Tok::Punct(b':'))
                    && matches!(prev, Some(Tok::Punct(b'{' | b',')));
                if (!after_dot || spread) && !is_key {
                    return Err(format!(
                        "`{name}` is forbidden: a kernel only depends on its arguments"
                    ));
                }
            }
            _ => {}
        }
    }
    if has_default_export {
        Ok(())
    } else {
        Err("the kernel needs `export default function ...`".into())
    }
}

/// How much there is to read in a kernel. Names, comments and formatting do not count, so the
/// numbers cannot be lowered by writing worse code.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Readability {
    pub code_lines: usize,
    pub tokens: usize,
    /// Decisions: `if`, loops, `case`, `catch`, `&&`, `||`, `??` and ternaries.
    pub branches: usize,
    pub max_depth: usize,
    pub longest_line: usize,
}

impl Readability {
    pub(crate) fn measure(src: &str) -> Self {
        let lexed = lex(src);
        let toks = &lexed.toks;
        let mut branches = 0usize;
        let mut depth = 0usize;
        let mut max_depth = 0usize;
        for (i, tok) in toks.iter().enumerate() {
            let next = toks.get(i + 1);
            let doubled = i > 0 && toks[i - 1] == *tok;
            match tok {
                Tok::Ident("if" | "for" | "while" | "case" | "catch")
                    if i == 0 || toks[i - 1] != Tok::Punct(b'.') =>
                {
                    branches += 1;
                }
                Tok::Punct(b'&' | b'|') if doubled => branches += 1,
                Tok::Punct(b'?') => {
                    let optional_chain = next == Some(&Tok::Punct(b'.'));
                    let first_of_two = next == Some(&Tok::Punct(b'?'));
                    if !optional_chain && !first_of_two {
                        branches += 1;
                    }
                }
                Tok::Punct(b'{') => {
                    depth += 1;
                    max_depth = max_depth.max(depth);
                }
                Tok::Punct(b'}') => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        Self {
            code_lines: lexed.code_lines,
            tokens: toks.len(),
            branches,
            max_depth,
            longest_line: lexed.longest_line,
        }
    }

    /// Points a candidate loses for being harder to maintain than `original`, from 0 to 50, and
    /// why. Growing by half is free: a fast path needs some room.
    pub(crate) fn penalty_against(&self, original: &Self) -> (f64, Vec<String>) {
        let mut points = 0.0;
        let mut reasons = Vec::new();
        let growth = |now: usize, before: usize| now as f64 / before.max(1) as f64;

        let size = growth(self.tokens, original.tokens);
        if size > 1.5 {
            points += (size - 1.5) * 12.0;
            reasons.push(format!("{size:.1}x as much code"));
        }
        // Small functions have few branches, so a couple more would look like a huge growth.
        let extra_branches = self.branches.saturating_sub(original.branches + 2);
        if extra_branches > 0 {
            points += extra_branches as f64 * 2.0;
            reasons.push(format!(
                "{} branches instead of {}",
                self.branches, original.branches
            ));
        }
        let deeper = self.max_depth.saturating_sub(original.max_depth + 1);
        if deeper > 0 {
            points += deeper as f64 * 4.0;
            reasons.push(format!("nested {} levels deep", self.max_depth));
        }
        if self.longest_line > 160 && self.longest_line > original.longest_line {
            points += 15.0;
            reasons.push(format!("a line of {} characters", self.longest_line));
        }
        (points.min(50.0), reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_kernels_pass_and_ambient_ones_do_not() {
        for ok in [
            "export default function f(s) { return s.toLowerCase(); }",
            "export default function f(s) { if ((s)) /* ok */ /process/.test(s); return s; }",
            "const RE = /[\"'`/]process/g;\nexport default (s) => s.replace(RE, '');",
            "// fetch the window\nexport default function f(o) { return `${o.self} process ${o.a ? `${o.b}` : ''}`; }",
            "export default function f(a) { return { window: a.location, date: a / 2 / 3 }; }",
            "export default function f(a) { if ((a)) /x if()/.test(a);\r\n return a.of / 2; }",
            "export default (s) => [.../process/.exec(s) ?? []];",
        ] {
            assert_eq!(check_js_source(ok), Ok(()), "{ok}");
        }
        for bad in [
            "import fs from 'node:fs'; export default function f() {}",
            "export default function f() { return import('node:fs'); }",
            "export default function f() { return process.env; }",
            "export default (s) => (s) / process.x / 2;",
            "export default (s) => s.if() / process.x / 2;",
            "export default function f(of, a) {\n  if (of / a) /x if()/.test(\"\");\n  return process.pid / 1;\n}",
            "export default (s) => s.return / process.x / 2;",
            "export default (s) => s++ / process.x / 2;",
            "export default () => 1./process.x/2;",
            "export default (s) => { {} /'/.test(process.x + ''); };",
            "export default /'/.test(process.x + '');",
            "export default () => 1; // \u{2028} process.exit();",
            "export default () => 1; // \r process.exit();",
            "#!`\nprocess.exit(); export default () => 1; // `",
            "class A { #if() { return 1; } f() { return this.#if() / process.x / 2; } } export default () => 1;",
            "export default function f() { return globalThis['process']; }",
            "export default function f() { return `${process.env.HOME}`; }",
            "export default function f() { return Date.now(); }",
            "export default function f() { return Math.random(); }",
            "export default function f() { return (() => {}).constructor('return 1')(); }",
            "export default function f() { return \\u0070rocess; }",
            "export default async function f() {}",
            "export default function f() { return [...self]; }",
            "function f() {}",
        ] {
            assert!(check_js_source(bad).is_err(), "must be rejected: {bad}");
        }
    }

    #[test]
    fn readability_ignores_comments_names_and_formatting() {
        let a = "export default function f(value) {\n  // why\n  if (value && value.x) return value ?? 1;\n  return value?.y;\n}\n";
        let b = "export default function f(v){if(v&&v.x)return v??1;return v?.y}";
        let (ra, rb) = (Readability::measure(a), Readability::measure(b));
        assert_eq!(ra.branches, 3);
        assert_eq!(ra.branches, rb.branches);
        assert!(ra.tokens.abs_diff(rb.tokens) <= 1);
        assert_eq!((ra.code_lines, rb.code_lines), (4, 1));
        assert_eq!(rb.penalty_against(&ra).0, 0.0);
    }

    #[test]
    fn long_or_tangled_code_loses_points() {
        let original = Readability::measure("export default (s) => s.trim();");
        let unrolled = format!(
            "export default function f(s) {{\n{}  return s;\n}}\n",
            "  if (s[0] === 'a' && s[1] === 'b') { s = s + 'x'; }\n".repeat(20)
        );
        let (points, reasons) = Readability::measure(&unrolled).penalty_against(&original);
        assert_eq!(points, 50.0);
        assert_eq!(reasons.len(), 3, "{reasons:?}");
    }

    #[test]
    fn unfinished_source_does_not_panic() {
        for src in [
            "`", "`${", "`${{", "}", "/", "/[", "'", "'\\", "/*", "\\", "é`$", "a?.",
        ] {
            let _ = check_js_source(src);
            let _ = Readability::measure(src);
        }
    }
}
