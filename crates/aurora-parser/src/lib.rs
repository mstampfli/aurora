//! Recursive-descent + Pratt parser for Aurora (grammar spec §3–§8).
//!
//! Items and statements are parsed by recursive descent; expressions use
//! precedence climbing (see `expr.rs`). The parser never panics on bad input:
//! it emits a diagnostic, inserts an `Error` node, and synchronizes to a
//! recovery point so a single mistake does not cascade.
//!
//! **Place in the graph.** Sits on `lexer`, `ast`, `span`, `diag`; feeds `check`, `typeck` and `codegen`.
//!
//! **Never.** Never infers types and never resolves cross-module names to definitions - it only mangles module paths so a later stage can.

mod expr;
mod flatten;
mod item;
mod modload;
mod pat;
mod stmt;
mod ty;

use aurora_ast::Module;
use aurora_diag::Diagnostic;
use aurora_lexer::{lex, Keyword, Token, TokenKind};
use aurora_span::Span;

pub use aurora_ast as ast;
pub use modload::{load_file_modules, load_file_modules_mapped};

/// Lex and parse `src` into a [`Module`] plus all diagnostics from both phases.
pub fn parse_str(src: &str) -> (Module, Vec<Diagnostic>) {
    let lexed = lex(src);
    let mut parser = Parser::new(lexed.tokens);
    let mut module = parser.parse_module();
    // Lower `mod` blocks to mangled top-level items so modules namespace cleanly, recording
    // which module reached for which along the way - after this pass the boundary is gone.
    let (items, cross_refs) = flatten::flatten_modules_tracked(module.items);
    module.items = items;
    module.cross_refs = cross_refs;
    let mut diags = lexed.diagnostics;
    diags.append(&mut parser.diags);
    (module, diags)
}

/// Parse an already-lexed token stream.
pub fn parse(tokens: Vec<Token>) -> (Module, Vec<Diagnostic>) {
    let mut parser = Parser::new(tokens);
    let module = parser.parse_module();
    (module, parser.diags)
}

/// Max expression/type nesting before the parser gives up. Bounds recursion so
/// pathological/generated input produces a diagnostic instead of a stack-overflow
/// abort (which is uncatchable and crashes the whole compiler). Kept well under
/// what would exhaust the stack: one expression nesting level is ~7 deep parser
/// frames, and the resulting AST is walked recursively by later passes too, so a
/// modest cap protects the whole pipeline. Real code never nests this deep.
pub(crate) const MAX_PARSE_DEPTH: u32 = 100;

/// The kind of item a token begins. See [`Parser::item_start`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ItemStart {
    /// An `@attr`, which precedes some other item.
    Attr,
    /// A `pub`, which precedes some other item.
    Vis,
    Use,
    Mod,
    Fn,
    Struct,
    Enum,
    Component,
    System,
    Trait,
    Impl,
    Pipeline,
    Const,
    Arena,
    Comptime,
}

pub(crate) struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    pub(crate) diags: Vec<Diagnostic>,
    /// When set, a `{` following a path does not begin a struct literal (used
    /// while parsing `if`/`while`/`for`/`match` heads). Grammar spec §5.3 note.
    restrict_struct: bool,
    /// Current expression/type recursion depth (see `MAX_PARSE_DEPTH`).
    depth: u32,
    /// Whether the depth cap has already been reported.
    ///
    /// The cap returns an `Error` node WITHOUT consuming a token, so a loop that
    /// keeps asking for another element gets one for free every time. Reporting
    /// it once per attempt is what turned a 99-deep expression into "memory
    /// allocation of 771751936 bytes failed", core dumped, in the SHIPPING
    /// compiler: the diagnostics vector, not the parse, was the memory. The loops
    /// are guarded too (see [`Parser::sep_list`]); this is the other half.
    depth_capped: bool,
}

impl Parser {
    pub(crate) fn new(mut tokens: Vec<Token>) -> Parser {
        // Guarantee a trailing Eof so cursor reads never go out of bounds.
        if !matches!(tokens.last().map(|t| &t.kind), Some(TokenKind::Eof)) {
            let at = tokens.last().map(|t| t.span.hi).unwrap_or(0);
            tokens.push(Token::new(TokenKind::Eof, Span::new(at, at)));
        }
        Parser {
            tokens,
            pos: 0,
            diags: Vec::new(),
            restrict_struct: false,
            depth: 0,
            depth_capped: false,
        }
    }

    // --- cursor --------------------------------------------------------------

    fn cur(&self) -> &Token {
        // pos is always in range because the stream ends in Eof and we never
        // advance past it.
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn kind(&self) -> &TokenKind {
        &self.cur().kind
    }

    fn nth_kind(&self, n: usize) -> &TokenKind {
        let i = (self.pos + n).min(self.tokens.len() - 1);
        &self.tokens[i].kind
    }

    fn prev(&self) -> &Token {
        &self.tokens[self.pos.saturating_sub(1)]
    }

    fn cur_span(&self) -> Span {
        self.cur().span
    }

    /// Span from a recorded start through the previously consumed token.
    fn finish(&self, start: Span) -> Span {
        start.to(self.prev().span)
    }

    fn is_eof(&self) -> bool {
        matches!(self.kind(), TokenKind::Eof)
    }

    fn bump(&mut self) -> Token {
        let tok = self.cur().clone();
        if !self.is_eof() {
            self.pos += 1;
        }
        tok
    }

    // --- predicates ----------------------------------------------------------

    /// True if the current token is the given dataless punctuation/operator kind.
    fn at(&self, k: &TokenKind) -> bool {
        std::mem::discriminant(self.kind()) == std::mem::discriminant(k)
    }

    fn at_kw(&self, kw: Keyword) -> bool {
        matches!(self.kind(), TokenKind::Kw(k) if *k == kw)
    }

    fn at_ident(&self) -> bool {
        matches!(self.kind(), TokenKind::Ident(_))
    }

    /// True if the current token is the contextual identifier `name`.
    fn at_ctx(&self, name: &str) -> bool {
        matches!(self.kind(), TokenKind::Ident(s) if s == name)
    }

    fn eat(&mut self, k: &TokenKind) -> bool {
        if self.at(k) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_kw(&mut self, kw: Keyword) -> bool {
        if self.at_kw(kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    /// Consume the contextual identifier `name` if present.
    fn eat_ctx(&mut self, name: &str) -> bool {
        if self.at_ctx(name) {
            self.bump();
            true
        } else {
            false
        }
    }

    // --- consuming with error reporting --------------------------------------

    /// Expect a dataless token; on mismatch emit an error and do not advance.
    fn expect(&mut self, k: &TokenKind) -> bool {
        if self.eat(k) {
            true
        } else {
            self.err_expected(&k.describe());
            false
        }
    }

    fn ident(&mut self) -> Ident {
        match self.kind().clone() {
            TokenKind::Ident(name) => {
                let span = self.cur_span();
                self.bump();
                Ident { name, span }
            }
            // Allow the contextual `self`/`Self` keywords to be requested by name
            // only where callers explicitly handle them; here we just error.
            _ => {
                self.err_expected("an identifier");
                let span = self.cur_span();
                Ident {
                    name: "<error>".into(),
                    span,
                }
            }
        }
    }

    // --- diagnostics & recovery ----------------------------------------------

    fn error(&mut self, span: Span, msg: impl Into<String>, label: impl Into<String>) {
        self.diags.push(
            Diagnostic::error(msg)
                .with_code("E0100")
                .primary(span, label),
        );
    }

    fn err_expected(&mut self, what: &str) {
        let found = self.kind().describe();
        let span = self.cur_span();
        self.error(
            span,
            format!("expected {what}, found {found}"),
            format!("expected {what}"),
        );
    }

    /// Skip tokens until a likely synchronization point: a top-level item
    /// keyword, a closing brace, or EOF. Used after a failed item/stmt.
    ///
    /// Whatever it discards is REPORTED. Silently eating source is how a stray
    /// `%` between two functions deleted the `const` that sat between them and
    /// left exactly one diagnostic, about the `%`.
    fn recover_to_item(&mut self) {
        let first = self.cur_span();
        let mut skipped = 0usize;
        while !self.is_eof() {
            if self.at(&TokenKind::RBrace) || self.starts_item() {
                break;
            }
            // A `;` ends the broken construct; consume it and stop.
            if self.eat(&TokenKind::Semi) {
                skipped += 1;
                break;
            }
            self.bump();
            skipped += 1;
        }
        if skipped > 0 {
            let span = first.to(self.prev().span);
            self.diags.push(
                Diagnostic::warning(format!(
                    "skipped {skipped} token(s) while recovering from the error above"
                ))
                .with_code("E0101")
                .primary(span, "this text was discarded, not compiled")
                .note("everything here is missing from the program; fix the error above and it comes back"),
            );
        }
    }

    /// What kind of item the current token BEGINS, if any.
    ///
    /// ONE classifier, read by both [`Parser::parse_item`]'s dispatch and
    /// [`Parser::starts_item`]'s recovery test. They used to be two lists that
    /// had to agree: recovery's omitted `Const` and the contextual `arena`, so
    /// `recover_to_item` bumped straight through a `const` between two functions
    /// and DELETED it, with no diagnostic. `pub const` survived, because `Pub`
    /// was in the recovery list - the asymmetry that pinned it.
    pub(crate) fn item_start(&self) -> Option<ItemStart> {
        use Keyword as K;
        let k = match self.kind() {
            TokenKind::At => return Some(ItemStart::Attr),
            TokenKind::Kw(K::Pub) => return Some(ItemStart::Vis),
            // `arena Physics : #level`, contextual so `arena` stays an
            // identifier everywhere else. `arena tmp {` is the EXPRESSION form
            // and is not an item.
            TokenKind::Ident(k)
                if k == "arena"
                    && matches!(self.nth_kind(1), TokenKind::Ident(_))
                    && matches!(self.nth_kind(2), TokenKind::Colon) =>
            {
                return Some(ItemStart::Arena)
            }
            TokenKind::Kw(k) => *k,
            _ => return None,
        };
        Some(match k {
            K::Use => ItemStart::Use,
            K::Mod => ItemStart::Mod,
            K::Fn => ItemStart::Fn,
            K::Struct => ItemStart::Struct,
            K::Enum => ItemStart::Enum,
            K::Component => ItemStart::Component,
            K::System => ItemStart::System,
            K::Trait => ItemStart::Trait,
            K::Impl => ItemStart::Impl,
            K::Pipeline => ItemStart::Pipeline,
            K::Const => ItemStart::Const,
            K::Comptime => ItemStart::Comptime,
            _ => return None,
        })
    }

    fn starts_item(&self) -> bool {
        self.item_start().is_some()
    }

    // --- lists ---------------------------------------------------------------

    /// Parse `f (sep f)* sep?` up to and including `close`.
    ///
    /// THE ONE SEPARATED-LIST LOOP. Six loops implemented `X ~ ","` three
    /// different ways - break-on-missing-comma, loop-to-close-with-a-guard, and
    /// break-then-expect - so the same production behaved differently depending
    /// on which bracket it was inside. One missing comma in a struct LITERAL
    /// broke out of the list, failed `expect(})` without advancing, unwound out
    /// of the enclosing block and closed `fn main` at the literal's brace: three
    /// `println` calls became zero Call nodes, and two whole statements vanished
    /// with no diagnostic at all. The identical production in a struct
    /// DECLARATION was fine, because that loop ran to the closing brace.
    ///
    /// Two invariants, both by construction:
    ///
    /// * It ALWAYS runs to `close`, so a list error can never escape its own
    ///   brackets and destroy the enclosing construct.
    /// * It ALWAYS makes forward progress, so no input can spin it - even when
    ///   `f` consumes nothing, which is exactly what the expression depth cap
    ///   does at 100 levels of nesting.
    ///
    /// `newline_separates` matches the ASI rule: where the language already lets
    /// a newline stand in for the separator (struct fields, enum variants, match
    /// arms), it does so here too rather than reporting an error the programmer
    /// cannot see.
    pub(crate) fn sep_list<T>(
        &mut self,
        close: &TokenKind,
        sep: &TokenKind,
        newline_separates: bool,
        f: impl FnMut(&mut Parser) -> T,
    ) -> Vec<T> {
        self.sep_list_with(close, sep, newline_separates, |_| false, f)
    }

    /// [`Parser::sep_list`], plus: an element that ALREADY CLOSED ITSELF needs no
    /// separator after it.
    ///
    /// `match k { 0 => { 1 } 1 => { 2 } }` is legal for the same reason
    /// `if c { .. } next()` is: the `}` ended it. The rule is one function -
    /// `stmt::is_block_expr` - so arm separation and statement separation cannot
    /// answer it differently.
    pub(crate) fn sep_list_with<T>(
        &mut self,
        close: &TokenKind,
        sep: &TokenKind,
        newline_separates: bool,
        self_delimiting: impl Fn(&T) -> bool,
        mut f: impl FnMut(&mut Parser) -> T,
    ) -> Vec<T> {
        let mut out = Vec::new();
        let mut reported = false;
        while !self.at(close) && !self.is_eof() {
            let before = self.pos;
            let elem = f(self);
            let closed_itself = self_delimiting(&elem);
            out.push(elem);
            if self.at(close) || self.is_eof() {
                if self.pos == before {
                    self.bump();
                    continue;
                }
                break;
            }
            if self.eat(sep) {
                continue;
            }
            if !closed_itself && !(newline_separates && self.cur().nl_before) && !reported {
                reported = true;
                self.err_expected(&sep.describe());
            }
            // Deliberately NOT a `break`: the list runs to its closing delimiter
            // so one missing separator costs one diagnostic, not the rest of the
            // enclosing function.
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(close);
        out
    }

    // --- entry ---------------------------------------------------------------

    fn parse_module(&mut self) -> Module {
        let mut items = Vec::new();
        while !self.is_eof() {
            let before = self.pos;
            if let Some(item) = self.parse_item() {
                items.push(item);
            }
            // Guarantee forward progress even if a sub-parser consumed nothing.
            if self.pos == before {
                self.bump();
            }
        }
        Module {
            items,
            cross_refs: Vec::new(),
        }
    }
}

// Re-export AST leaf used pervasively in parser modules.
use aurora_ast::Ident;
