//! Source positions for the Aurora toolchain.
//!
//! A [`Span`] is a half-open byte range `[lo, hi)` into a source buffer.
//! [`SourceFile`] owns one file's text and answers the line/column queries the
//! diagnostics renderer needs.
//!
//! When a program is more than one file, the file modules are expanded by
//! APPENDING their text to the entry file's and lexing the result as one buffer,
//! so a `Span` is an offset into that concatenation. [`SourceMap`] is what turns
//! such an offset back into the file that owns it plus the offset inside it
//! ([`SourceMap::locate`] / [`SourceMap::resolve`]); without it every diagnostic
//! inside a file module named the entry file and a line number that file does
//! not have.
//!
//! **Place in the graph.** Depends on nothing, and everything depends on it.
//!
//! **Never.** Never knows about files, text or diagnostics: a span is two offsets.

use std::fmt;
use std::ops::Range;

/// Identifies one source file within a [`SourceMap`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SourceId(pub u32);

/// A half-open byte range `[lo, hi)` into a source file.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub lo: u32,
    pub hi: u32,
}

impl Span {
    /// A placeholder span for compiler-synthesized nodes with no source text.
    pub const DUMMY: Span = Span { lo: 0, hi: 0 };

    #[inline]
    pub fn new(lo: u32, hi: u32) -> Span {
        debug_assert!(lo <= hi, "span lo ({lo}) must be <= hi ({hi})");
        Span { lo, hi }
    }

    /// The smallest span covering both `self` and `other`.
    #[inline]
    pub fn to(self, other: Span) -> Span {
        Span {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    #[inline]
    pub fn len(self) -> u32 {
        self.hi - self.lo
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.lo == self.hi
    }

    #[inline]
    pub fn range(self) -> Range<usize> {
        self.lo as usize..self.hi as usize
    }
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.lo, self.hi)
    }
}

/// A 1-based line/column location. Columns count Unicode scalar values, not
/// bytes, so multi-byte characters do not skew caret alignment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

/// One source file: its name, full text, and a cached index of line starts.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub name: String,
    pub src: String,
    /// Byte offset of the start of each line. `line_starts[0] == 0`.
    line_starts: Vec<u32>,
}

impl SourceFile {
    pub fn new(name: impl Into<String>, src: impl Into<String>) -> SourceFile {
        let src = src.into();
        let mut line_starts = vec![0u32];
        for (i, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        SourceFile {
            name: name.into(),
            src,
            line_starts,
        }
    }

    /// The text covered by `span`.
    pub fn slice(&self, span: Span) -> &str {
        &self.src[span.range()]
    }

    /// Convert a byte offset to a 1-based line/column.
    pub fn line_col(&self, offset: u32) -> LineCol {
        // Largest line whose start is <= offset.
        let line_idx = match self.line_starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        let line_start = self.line_starts[line_idx] as usize;
        let off = (offset as usize).min(self.src.len());
        let col = self.src[line_start..off].chars().count() as u32 + 1;
        LineCol {
            line: line_idx as u32 + 1,
            col,
        }
    }

    /// The text of a 1-based line, without its trailing newline.
    pub fn line_text(&self, line: u32) -> &str {
        let idx = (line as usize).saturating_sub(1);
        let start = self.line_starts.get(idx).copied().unwrap_or(0) as usize;
        let end = self
            .line_starts
            .get(idx + 1)
            .map(|&e| e as usize)
            .unwrap_or(self.src.len());
        self.src[start..end].trim_end_matches(['\n', '\r'])
    }

    pub fn line_count(&self) -> u32 {
        self.line_starts.len() as u32
    }
}

/// A collection of source files addressed by [`SourceId`], each placed at a byte
/// offset in one CONCATENATED buffer.
///
/// **Why the offsets.** File modules are expanded by appending each loaded file's
/// text to the entry file's, and the whole thing is then lexed as one buffer - so
/// every [`Span`] downstream is an offset into the concatenation, not into any
/// one file. The expansion pass knew each file's byte range and then threw it
/// away, so every diagnostic inside a file module was rendered against the ENTRY
/// file: measured, an undefined name on line 4 of `helper.aur` was reported as
/// `main.aur:13:5`, with helper.aur's source text printed under the caret, in a
/// file that has five lines. Correct text under a wrong location is worse than no
/// location, because it reads as authoritative.
///
/// [`SourceMap::locate`] is the missing half: it turns a global offset back into
/// the file that owns it and the offset within that file, which is what a
/// renderer needs to name the right file and count the right line.
///
/// Files are kept sorted by start offset, so lookup is a binary search rather
/// than a scan - a renderer asks once per diagnostic, and a build can have many.
#[derive(Default, Debug)]
pub struct SourceMap {
    files: Vec<SourceFile>,
    /// `starts[i]` is where `files[i]` begins in the concatenated buffer.
    /// Non-decreasing.
    starts: Vec<u32>,
}

impl SourceMap {
    pub fn new() -> SourceMap {
        SourceMap::default()
    }

    /// Add `file` immediately after the last one (at offset 0 if it is the first).
    pub fn add(&mut self, file: SourceFile) -> SourceId {
        let at = self.end();
        self.add_at(file, at)
    }

    /// Add `file`, which begins at byte `start` of the concatenated buffer.
    ///
    /// # Panics
    /// If `start` is before the end of the previously added file. The map exists
    /// to answer "which file owns this offset", and overlapping files have no
    /// answer - a caller that expands by APPENDING (the only way file modules are
    /// expanded, precisely so earlier offsets stay valid) never hits this.
    pub fn add_at(&mut self, file: SourceFile, start: u32) -> SourceId {
        assert!(
            start >= self.end(),
            "source files must be added in buffer order: {start} is before the end of the \
             previous file ({})",
            self.end()
        );
        let id = SourceId(self.files.len() as u32);
        self.files.push(file);
        self.starts.push(start);
        id
    }

    pub fn get(&self, id: SourceId) -> &SourceFile {
        &self.files[id.0 as usize]
    }

    /// Where `id`'s text begins in the concatenated buffer.
    pub fn start_of(&self, id: SourceId) -> u32 {
        self.starts[id.0 as usize]
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// End of the last file in the buffer (0 when empty).
    fn end(&self) -> u32 {
        match self.files.last() {
            Some(f) => self.starts[self.files.len() - 1] + f.src.len() as u32,
            None => 0,
        }
    }

    /// Which file owns buffer offset `offset`, and the offset WITHIN that file.
    ///
    /// `None` when the offset falls in the glue between files (the wrapper text
    /// the expansion injects belongs to no source file) or past the end. A
    /// renderer that gets `None` should say so rather than invent a file: naming
    /// the wrong one is the defect this type exists to fix.
    pub fn locate(&self, offset: u32) -> Option<(SourceId, u32)> {
        // Largest start <= offset.
        let i = match self.starts.binary_search(&offset) {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let local = offset - self.starts[i];
        if (local as usize) < self.files[i].src.len() {
            Some((SourceId(i as u32), local))
        } else {
            None
        }
    }

    /// A whole span translated into its owning file's coordinates.
    ///
    /// `None` unless BOTH ends land in the same file - a span that straddles the
    /// boundary between two file modules describes no single source text, and
    /// clipping it silently would put a caret under the wrong line.
    pub fn resolve(&self, span: Span) -> Option<(SourceId, Span)> {
        let (id, lo) = self.locate(span.lo)?;
        // An empty or one-past-the-end `hi` is still inside the same file.
        let hi_probe = if span.hi > span.lo {
            span.hi - 1
        } else {
            span.lo
        };
        let (id2, _) = self.locate(hi_probe)?;
        if id != id2 {
            return None;
        }
        Some((id, Span::new(lo, lo + span.len())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_join_and_len() {
        let a = Span::new(2, 5);
        let b = Span::new(10, 12);
        assert_eq!(a.to(b), Span::new(2, 12));
        assert_eq!(a.len(), 3);
        assert!(!a.is_empty());
        assert!(Span::DUMMY.is_empty());
    }

    #[test]
    fn line_col_basic() {
        let f = SourceFile::new("t.aur", "let x = 1\nlet y = 2\n");
        assert_eq!(f.line_col(0), LineCol { line: 1, col: 1 });
        assert_eq!(f.line_col(4), LineCol { line: 1, col: 5 });
        // first byte of line 2 ("let y") is right after the '\n' at offset 9
        assert_eq!(f.line_col(10), LineCol { line: 2, col: 1 });
        assert_eq!(f.line_text(2), "let y = 2");
    }

    /// The defect: a span inside an appended file module must name THAT file and
    /// THAT file's line, not the entry file's.
    #[test]
    fn a_span_in_an_appended_file_names_that_file() {
        let main = "fn main() {\n  helper::go()\n}\n";
        // What the expansion injects between files belongs to no source file.
        let glue = "\n// file module `helper`\nmod helper {\n";
        let helper = "fn go() {\n  let a = 1\n  let b = x\n}\n";

        let mut map = SourceMap::new();
        let m = map.add(SourceFile::new("main.aur", main));
        let h = map.add_at(
            SourceFile::new("helper.aur", helper),
            (main.len() + glue.len()) as u32,
        );

        // An offset in the entry file resolves to the entry file, unchanged.
        let (id, local) = map.locate(3).expect("inside main.aur");
        assert_eq!(id, m);
        assert_eq!(map.get(id).line_col(local), LineCol { line: 1, col: 4 });

        // The undefined `x` is on line 3 of helper.aur. Its buffer offset is
        // well past the end of main.aur, which has only three lines - reported
        // against main.aur it named a line that does not exist.
        let x_in_helper = helper.find('x').unwrap() as u32;
        let x_global = (main.len() + glue.len()) as u32 + x_in_helper;
        let (id, local) = map.locate(x_global).expect("inside helper.aur");
        assert_eq!(id, h);
        assert_eq!(map.get(id).name, "helper.aur");
        assert_eq!(map.get(id).line_col(local), LineCol { line: 3, col: 11 });

        // The glue belongs to nobody, and saying so beats naming a file at random.
        assert_eq!(map.locate(main.len() as u32 + 4), None);

        // A whole span comes back in the owning file's coordinates.
        let (id, sp) = map
            .resolve(Span::new(x_global, x_global + 1))
            .expect("resolvable");
        assert_eq!(id, h);
        assert_eq!(map.get(id).slice(sp), "x");

        // A span straddling two files describes no single text, so: None.
        assert_eq!(map.resolve(Span::new(1, x_global + 1)), None);
    }

    #[test]
    fn line_col_counts_chars_not_bytes() {
        // 'é' is two bytes; the 'x' after it should be column 3, not 4.
        let f = SourceFile::new("t.aur", "éx");
        let x_off = "é".len() as u32;
        assert_eq!(f.line_col(x_off), LineCol { line: 1, col: 2 });
    }
}
