//! Diagnostics: the user-facing errors, warnings, and notes the toolchain emits.
//!
//! Diagnostics are a first-class output of every compiler phase. A
//! [`Diagnostic`] is built with a fluent API and rendered against a
//! [`SourceFile`] into an `rustc`/Elm-style snippet with a caret underline.
//! The renderer is deterministic so it can back snapshot tests.
//!
//! **Place in the graph.** Sits on `aurora-span`; every stage above emits through it.
//!
//! **Never.** Never decides whether a program is valid - it carries the verdict, it does not reach it.

use std::fmt::Write as _;

use aurora_span::{SourceFile, Span};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Severity {
    Error,
    Warning,
    Note,
    Help,
}

impl Severity {
    fn header(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
            Severity::Help => "help",
        }
    }
}

/// A span annotation within a diagnostic. The `primary` label points at the
/// root cause; `secondary` labels add supporting context.
#[derive(Clone, Debug)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub primary: bool,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub severity: Severity,
    /// Stable diagnostic code, e.g. `"E0001"`.
    pub code: Option<String>,
    pub message: String,
    pub labels: Vec<Label>,
    pub notes: Vec<String>,
}

impl Diagnostic {
    pub fn new(severity: Severity, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            severity,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn error(message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Severity::Error, message)
    }

    pub fn warning(message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Severity::Warning, message)
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Diagnostic {
        self.code = Some(code.into());
        self
    }

    /// Attach the primary label (the caret points here).
    pub fn primary(mut self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: true,
        });
        self
    }

    /// Attach a supporting label.
    pub fn secondary(mut self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: false,
        });
        self
    }

    pub fn note(mut self, note: impl Into<String>) -> Diagnostic {
        self.notes.push(note.into());
        self
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// Render this diagnostic against `file` into a multi-line string.
    pub fn render(&self, file: &SourceFile) -> String {
        let mut out = String::new();

        // Header: `error[E0001]: message`
        match &self.code {
            Some(code) => write!(out, "{}[{}]", self.severity.header(), code).unwrap(),
            None => write!(out, "{}", self.severity.header()).unwrap(),
        }
        writeln!(out, ": {}", self.message).unwrap();

        // Determine gutter width from the largest line number we'll print.
        let max_line = self
            .labels
            .iter()
            .map(|l| file.line_col(l.span.lo).line)
            .max()
            .unwrap_or(1);
        let gutter = max_line.to_string().len();

        // `--> name:line:col` for the primary label (or first label).
        let anchor = self
            .labels
            .iter()
            .find(|l| l.primary)
            .or_else(|| self.labels.first());
        if let Some(l) = anchor {
            let lc = file.line_col(l.span.lo);
            writeln!(
                out,
                "{:width$}--> {}:{}:{}",
                "",
                file.name,
                lc.line,
                lc.col,
                width = gutter + 1
            )
            .unwrap();
        }

        // One snippet per label, in source order.
        let mut labels: Vec<&Label> = self.labels.iter().collect();
        labels.sort_by_key(|l| (l.span.lo, l.span.hi));
        for l in labels {
            render_snippet(&mut out, file, l, gutter);
        }

        for note in &self.notes {
            writeln!(out, "{:width$}= note: {}", "", note, width = gutter + 1).unwrap();
        }

        out
    }
}

fn render_snippet(out: &mut String, file: &SourceFile, label: &Label, gutter: usize) {
    let start = file.line_col(label.span.lo);
    let line_text = file.line_text(start.line);

    // ` | `
    writeln!(out, "{:width$} |", "", width = gutter).unwrap();
    // `LL | source text`
    writeln!(
        out,
        "{:>width$} | {}",
        start.line,
        line_text,
        width = gutter
    )
    .unwrap();

    // Caret line. Column is 1-based; underline length is the span length on this
    // line (clamped so a multi-line span just underlines to end of line).
    let caret_col = start.col.saturating_sub(1) as usize;
    let line_chars = line_text.chars().count();
    let span_chars = file
        .slice(label.span)
        .chars()
        .take_while(|&c| c != '\n')
        .count()
        .max(1);
    let underline_len = span_chars.min(line_chars.saturating_sub(caret_col)).max(1);
    let caret = if label.primary { '^' } else { '-' };

    let mut caret_line = String::new();
    for _ in 0..caret_col {
        caret_line.push(' ');
    }
    for _ in 0..underline_len {
        caret_line.push(caret);
    }
    if label.message.is_empty() {
        writeln!(out, "{:width$} | {}", "", caret_line, width = gutter).unwrap();
    } else {
        writeln!(
            out,
            "{:width$} | {} {}",
            "",
            caret_line,
            label.message,
            width = gutter
        )
        .unwrap();
    }
}

/// A small accumulator phases push diagnostics into.
#[derive(Default, Debug)]
pub struct Diagnostics {
    pub items: Vec<Diagnostic>,
}

impl Diagnostics {
    pub fn new() -> Diagnostics {
        Diagnostics::default()
    }

    pub fn push(&mut self, d: Diagnostic) {
        self.items.push(d);
    }

    pub fn has_errors(&self) -> bool {
        self.items.iter().any(Diagnostic::is_error)
    }

    pub fn error_count(&self) -> usize {
        self.items.iter().filter(|d| d.is_error()).count()
    }

    pub fn render_all(&self, file: &SourceFile) -> String {
        self.items
            .iter()
            .map(|d| d.render(file))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_caret_under_span() {
        let file = SourceFile::new("t.aur", "let x = @\n");
        let at = file.src.find('@').unwrap() as u32;
        let d = Diagnostic::error("unexpected character `@`")
            .with_code("E0001")
            .primary(Span::new(at, at + 1), "not valid here")
            .note("attributes attach to items, not expressions");
        let rendered = d.render(&file);

        assert!(rendered.contains("error[E0001]: unexpected character `@`"));
        assert!(rendered.contains("--> t.aur:1:9"));
        assert!(rendered.contains("1 | let x = @"));
        assert!(rendered.contains("^ not valid here"));
        assert!(rendered.contains("= note: attributes attach to items"));
    }

    /// AN ERROR CODE MEANS ONE THING.
    ///
    /// A code is the stable identifier somebody searches for, so the same one
    /// emitted by two crates for two unrelated rules makes every search
    /// ambiguous and every doc entry a coin flip. That is not hypothetical: four
    /// codes meant two things each - `E0320`-`E0323` were escaping closures,
    /// slices and reference positions in `aurora-check` AND pattern errors in
    /// `aurora-typeck` - and `docs/01` documented both meanings in two separate
    /// tables without either noticing the other. A fifth was nearly shipped when
    /// a new rule reached for `E0330`, which `aurorac` already used for an
    /// undeclared module dependency.
    ///
    /// Blocks, so a new code has an obvious home:
    ///
    /// | range | crate |
    /// |---|---|
    /// | `E0001`, `E01xx` | `aurora-lexer`, `aurora-parser` |
    /// | `E02xx` | `aurora-check` |
    /// | `E03xx` | `aurora-typeck` |
    /// | `E04xx` | `aurora-codegen`, `aurora-runtime` |
    /// | `E0330` | `aurorac`, the driver |
    ///
    /// The blocks are a convention; ONE FILE PER CODE is the invariant, and it is
    /// what this asserts. Scanning stops at `#[cfg(test)]` because a test
    /// rendering somebody else's diagnostic - as the one above does - is not a
    /// second definition of it.
    ///
    /// **Per CRATE was too weak, and it let one through the day it was written.**
    /// `owns.rs` took `E0210` while `resolve.rs` already had it - same crate, so
    /// the check saw nothing, and the code meant both "something that is not the
    /// owner writes this component" and an unresolved-name error. A rule lives in
    /// one file; two files emitting one code is two rules wearing one name, which
    /// is the whole defect. Several sites in ONE file are fine - that is one rule
    /// with several call sites, and `ecs.rs` has five for `E0317`.
    #[test]
    fn an_error_code_belongs_to_one_file() {
        use std::collections::BTreeMap;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/")
            .to_path_buf();
        let mut owners: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
        let mut files = Vec::new();
        collect_rs(&root, &mut files);
        assert!(
            files.len() > 20,
            "found only {} source files under {} - this test would pass by seeing nothing",
            files.len(),
            root.display()
        );
        for f in &files {
            let Ok(src) = std::fs::read_to_string(f) else {
                continue;
            };
            let rel = f
                .strip_prefix(&root)
                .unwrap_or(f)
                .to_string_lossy()
                .to_string();
            let krate = rel.split('/').next().unwrap_or("?").to_string();
            for (i, line) in src.lines().enumerate() {
                // Test code may legitimately quote another crate's code.
                if line.contains("#[cfg(test)]") {
                    break;
                }
                // A QUOTED CODE ANYWHERE, not just inside `with_code(..)`.
                //
                // Scanning only the call site made this blind to every code
                // declared as a constant - `pub const E_FOREIGN_WRITE: &str =
                // "E0213";` with `.with_code(E_FOREIGN_WRITE)` at the use - and
                // that is how most of them are written now. The check reported
                // clean against a planted collision, which is the one failure a
                // gate may not have.
                let trimmed = line.trim_start();
                if trimmed.starts_with("//") {
                    continue;
                }
                let Some(rest) = line.split_once("\"E0") else {
                    continue;
                };
                let Some((digits, _)) = rest.1.split_once('"') else {
                    continue;
                };
                if digits.len() != 3 || !digits.chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let code = format!("E0{digits}");
                let code = code.as_str();
                owners
                    .entry(code.to_string())
                    .or_default()
                    .entry(rel.clone())
                    .or_default()
                    .push(format!("{rel}:{}", i + 1));
            }
        }
        assert!(
            !owners.is_empty(),
            "no `with_code(\"E....\")` found at all - the scan is broken, not the tree"
        );
        let clashes: Vec<String> = owners
            .iter()
            .filter(|(_, by)| by.len() > 1)
            .map(|(code, by)| {
                let where_ = by
                    .iter()
                    .map(|(k, sites)| format!("{k} ({})", sites.join(", ")))
                    .collect::<Vec<_>>()
                    .join(" vs ");
                format!("{code}: {where_}")
            })
            .collect();
        assert!(
            clashes.is_empty(),
            "{} error code(s) are emitted from more than one FILE, so each means two \
             things and a search for one finds both:\n  {}",
            clashes.len(),
            clashes.join("\n  ")
        );
    }

    fn collect_rs(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                // `target/` is build output, and `tests/` is test code.
                let name = p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                if name == "target" || name == "tests" {
                    continue;
                }
                collect_rs(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
}
