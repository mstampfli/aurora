# Aurora — Grammar & Type System Specification

> Version 0.1 (design). Target: a statically-typed, AOT-compiled, GC-free language
> for game development with first-class ECS, GPU shaders, and replication.

This document is the normative reference for **syntax** (EBNF) and **static
semantics** (the type system). It is written to be *implementable*: every rule
here maps to a phase in the frontend (lexer → parser → resolver → typer → region
checker → borrow checker).

> **How to read the NOT IMPLEMENTED notes.** Parts of this specification describe
> a language Aurora is not yet. Every one of them is marked **NOT IMPLEMENTED**
> where it is written, with what the compiler actually does — not in a footnote,
> because a normative reference that describes a different language is the most
> expensive kind of wrong: it is trusted. The marked surfaces are `~T` as a value,
> `rc<T>`/`weak<T>`/`.share()`, `defer`, swizzles, `Option` constructors,
> `Handle<T>` as a producible value, and dynamic arrays. `AUDIT.md` is where any
> of this changing gets recorded.
>
> `x |> f(a)` with extra arguments came off that list: both backends always
> desugared it and only the checker did not (§5.2).
>
> Everything else here is real, including the ones most often assumed not to be:
> `trait`/`impl Trait for T`/`dyn Trait`, `pipeline`, `comptime`, generics over
> functions, structs and enums, closures, `mod`, and `@extern`.
>
> **NOT IMPLEMENTED: system parameters.** This list used to name them as real.
> They parse and check, and then every one is bound to the integer 0 because
> `run_systems()` dispatches with no arguments and there is no resource registry
> to bind them from. Reading one is now `E0214` rather than a silent zero - see
> §6.2d.

---

## 0. Design invariants the grammar must protect

1. **One source language for CPU and GPU.** Shader functions are ordinary
   functions tagged with a stage attribute; they parse with the same grammar but
   are type-checked against a restricted GPU sub-environment (§7.6).
2. **No GC.** All heap data is either single-owner (`~T`), refcounted (`rc<T>`),
   or region-bound (`#frame`/`#level`/`#perm`). The grammar makes the region a
   syntactic property of allocation, so the checker never has to guess.
   *Of these three, regions are what ships: `~T` has a move checker but no way to
   build a value, and `rc<T>` has neither (§8.1).*
3. **Borrow checking is opt-in.** Value types (POD structs, primitives) copy
   freely. Borrow/lifetime rules apply *only* to references into owned/region
   memory (§8). Everyday gameplay code never sees a lifetime annotation.
4. **ECS is syntax, not a library.** `component`, `system`, and `query` are
   keywords so the scheduler/codegen can reason about data access (§6).

---

## 1. Notation

EBNF conventions used below:

```
A ::= B          definition
A | B            alternation
A B              concatenation (sequence)
[ A ]            optional
{ A }            zero or more
( A )            grouping
"kw"             terminal keyword / literal
A?               equivalent to [ A ]
A*               equivalent to { A }
A+               one or more
A ~ sep          one or more A separated by sep (trailing sep allowed)
```

Whitespace and comments are insignificant except as token separators. Newlines
are **not** statement terminators; statements end at `;` *or* are inferred by the
parser via offside/expression-completion (ASI-style but conservative — see §3.3).

---

## 2. Lexical grammar

### 2.1 Comments
```
LineComment  ::= "//" {any char except newline}
BlockComment ::= "/*" {any char} "*/"          // nestable
DocComment   ::= "///" {any char except newline}
```

### 2.2 Identifiers & keywords
```
ident   ::= (letter | "_") {letter | digit | "_"}
letter  ::= "a".."z" | "A".."Z"
digit   ::= "0".."9"
```

Reserved keywords:
```
let mut fn return if else match for while loop break continue
struct enum component system trait impl pipeline use mod pub
true false comptime unsafe self Self as in where defer spawn despawn
query and or not
```

Type-level / contextual keywords (not reserved as identifiers everywhere):
```
f32 f64 i8 i16 i32 i64 u8 u16 u32 u64 bool char str void
Vec2 Vec3 Vec4 Mat2 Mat3 Mat4 Quat Color Transform Time Entity
```

### 2.3 Literals
```
IntLit    ::= digit {digit | "_"} [IntSuffix]
            | "0x" hexdigit {hexdigit | "_"}
            | "0b" ("0"|"1") {("0"|"1")|"_"}
IntSuffix ::= "i8"|"i16"|"i32"|"i64"|"u8"|"u16"|"u32"|"u64"
FloatLit  ::= digit {digit|"_"} "." digit {digit|"_"} [Exp] [FloatSuffix]
            | digit {digit|"_"} Exp [FloatSuffix]
Exp       ::= ("e"|"E") ["+"|"-"] digit+
FloatSuffix ::= "f32" | "f64"
BoolLit   ::= "true" | "false"
CharLit   ::= "'" (escape | any-char) "'"
StrLit    ::= '"' { escape | any-char-except-quote } '"'
RawStrLit ::= 'r"' {any char} '"'            // no escapes
```

Default numeric types: an unsuffixed `FloatLit` defaults to **`f64`** and an
unsuffixed `IntLit` to **`i64`**. These defaults are overridden by bidirectional
inference from context (§7.2).

This says f32/i32 in the design and it is not what shipped. Measured on the
release binary: `0.1 + 0.2` prints `0.30000000000000004` (an f32 sum prints
`0.3`), `1.0e300` and `3000000000` both round-trip, and every float in the ABI
table is `F64`.

**NOT IMPLEMENTED: sized numeric types.** A suffix or annotation narrowing to
`i32`/`u8`/`f32` is a no-op at RUNTIME: every integer lives in an 8-byte slot and
every float is an `f64`. Measured: `let c: f32 = 0.1` then `c + 0.2` prints
`0.30000000000000004`, and `let c: u32 = 0 - 1` prints `-1`. Both backends agree,
so no differential test can see it; treat a sized numeric annotation as a
statement of intent until `AUDIT.md` says otherwise.

Two parts of it ARE enforced, because both are decidable from the types alone
and both used to be silent:

- A LITERAL must fit its annotation. `let b: u8 = 300` and
  `let a: i32 = 3000000000` are `E0328`, at every position that checks a value
  against a declared type — a `let`, an argument, a struct field, an enum
  payload, a `const`. What is still not caught is a value that arrives by
  ARITHMETIC (`0 - 1` above): that is the representation, not the type.
- Two numerics of the same kind must agree on their width (§7.4). `i32 + i64`
  and `f32 + f64` are errors, in either operand order.

### 2.4 Sigils & operators (the distinctive ones)
```
"~"   owned-heap pointer type / move
"&"   shared reference        "&mut"  mutable reference
"#"   region prefix: #frame #level #perm
"@"   attribute introducer
"->"  return type             "=>" match arm / closure body
".."  range (exclusive)       "..=" range (inclusive)
"|>"  pipe operator (UFCS sugar)
swizzle access via "." on vector types: v.xyz, v.xxzw, v.rgb
```

**NOT IMPLEMENTED: `~` as a value, and swizzles.** `~e` parses and passes `check`,
then the backend refuses it: "unsupported unary operator in JIT". `~T` as a
parameter TYPE is checked (`fn f(p: ~P)` rejects a plain `P` with `E0300`), so the
move checker of §8.1 is real, but nothing can produce a `~T` to hand it. A swizzle
is `E0301: no field 'xy' on 'Vec3'` — `Vec2`/`Vec3` are prelude structs with named
`x`/`y`/`z` fields (`docs/04`), not builtin vector types.

---

## 3. Top-level structure

### 3.1 Program / module
```
Program     ::= { Item }
Item        ::= Attr* Vis? ( UseDecl | ModDecl | FnDecl | StructDecl
                           | EnumDecl | ComponentDecl | SystemDecl
                           | TraitDecl | ImplDecl | PipelineDecl
                           | ConstDecl | ComptimeBlock )
Vis         ::= "pub"
Attr        ::= "@" ident [ "(" AttrArgs ")" ]
AttrArgs    ::= AttrArg ~ ","
AttrArg     ::= ident "=" Expr | "." ident | Expr
UseDecl     ::= "use" Path [ "as" ident ] ";"
ModDecl     ::= "mod" ident ( "{" {Item} "}" | ";" )
Path        ::= ident { "::" ident }
ConstDecl   ::= "const" ident ":" Type "=" Expr ";"
ComptimeBlock ::= "comptime" Block
```

A module lowers to top-level items with `NAME::`-prefixed names, so two modules may
define same-named items without colliding, and nesting composes (`mod a { mod b {
fn f } }` defines `a::b::f`). A reference from inside a module to a sibling item is
resolved to the prefixed name; a name the module does not define itself resolves
against the top level, so a module can use the entry file's items and the standard
prelude unqualified.

**Manifest modules must declare what they use.** A module resolved through an `aurora.toml`
`[dependencies]` entry may only name modules that entry lists. Reaching into one it did not
declare is `E0330`, and the error names the manifest to add it to.

This is a rule about the manifest graph rather than about lowering, and it exists because
lowering cannot express it: modules are flattened into one scope BEFORE type-checking, so by then
`map::room_at` and a local `room_at` are the same kind of mangled name and no boundary survives
for the checker to see. Without the rule a declared dependency graph is decoration - any module
can call anything that happens to be in the build. File modules (`mod NAME;`) are unaffected:
they have no manifest and are siblings by construction.

**File modules.** The bodiless form `mod NAME;` loads its items from `NAME.aur`:

* `NAME.aur` is resolved **relative to the directory of the file that declares it**.
  A module name is a single identifier, so it can hold no path separator: every
  module of a program is therefore a sibling of the entry file, and module name and
  file name are one-to-one.
* **One file is one module**, and modules form a **flat** namespace under a
  single-segment prefix: if `a.aur` declares `mod b;`, `b`'s items are `b::item`,
  not `a::b::item`. A loaded file may declare file modules of its own.
* A module is loaded **at most once**. Re-declaring an already-loaded module is a
  no-op, so a diamond (two files that both declare a third) defines its items once,
  and two files that declare each other terminate rather than recurse forever.
* The entry file is the root module and is never re-loaded under a prefix.
* A module whose file is missing is a hard error (`E0110`) naming the path that was
  looked for; it never silently contributes nothing.
* Not supported, and reported as errors rather than silently ignored: path modules
  (`mod a::b;` - declare `mod b;` instead) and directory modules (`NAME/mod.aur`).

Both module forms produce the same prefixed top-level items, so type checking, the
JIT (`aurorac run`) and the AOT backend (`aurorac build`) all see them identically.

A `const` has no runtime storage: each use is replaced by its initializer. That
makes a const readable from every function with no initialization order to get
wrong, including through a module path (`m::LIMIT`). A const defined in terms of
itself is an error.

### 3.2 Functions
```
FnDecl   ::= "fn" ident [ Generics ] "(" [ Params ] ")" [ "->" Type ]
             [ WhereClause ] Block
Params   ::= Param ~ ","
Param    ::= ["mut"] ident ":" Type
           | "self" | "&self" | "&mut self"
Generics ::= "<" GenericParam ~ "," ">"
GenericParam ::= ident [ ":" TraitBound ]
TraitBound   ::= Path { "+" Path }
WhereClause  ::= "where" ( ident ":" TraitBound ) ~ ","
```

### 3.3 Statement termination (ASI rule)
A statement is terminated by `;`. When `;` is absent, a **newline** terminates it
if the tokens so far form a complete statement/expression and the next token does
not continue it. A trailing expression with no `;` in a block is the block's value
(§5.1). This keeps the language brace-delimited and unambiguous while letting most
lines omit `;`.

What continues a statement across a newline:

| next token | continues? |
|---|---|
| an infix or postfix operator, `.`, `?`, `as` | yes |
| `(` or `[` | **no** — a new line beginning with `(` or `[` is a new statement |
| `{` in expression position | yes (a block/struct literal already in progress) |
| anything else | no |

`(` and `[` deliberately do NOT continue a statement, which is the one place this
rule differs from what a purely token-based reading would give. The reason is that
they are the two tokens that are both a postfix operator and a perfectly good way
to START a line:

```
let f = g          // f is g, and the next line is its own statement
(1 + 2) * 3        // NOT g(1 + 2) * 3
```

Without the newline rule, every parenthesised or bracketed line silently became a
call or an index on the line above, and nothing said so. The same rule governs the
optional operand of `return`, `break` and a range end: a newline after `return`
means it returns nothing.

```
fn f() -> i64 { return
7 }                        // returns NOTHING; `7` is a separate statement
let r = 0..
println(n)                 // an unbounded range, then a call - not `0..println(n)`
```

---

## 4. Aggregate & nominal declarations

### 4.1 Structs (value types by default)
```
StructDecl ::= "struct" ident [ Generics ] "{" [ FieldList ] "}"
             | "struct" ident [ Generics ] "(" [ Type ~ "," ] ")" ";"  // tuple struct
FieldList  ::= Field ~ ","
Field      ::= Attr* Vis? ident ":" Type [ "=" Expr ]      // default value optional
```

Structs are **POD value types**: automatically storaged, copied on assignment unless
they (transitively) contain an `~T` or `rc<T>` field, which makes them *move/own*
types (§8.1). Field defaults enable `Foo { .. }` partial init.

Storage is by size, and the choice is the compiler's, not the program's. A struct
small enough to sit in a machine stack frame does; one of 4 KiB or more is placed in
a per-thread **value stack** instead, because a frame that grew with struct size
overflowed a thread's stack reserve (1 MB by default on Windows, with no on-demand
growth). Either way the lifetime is the enclosing call and the semantics are
identical: the value is released when the function returns, and a pointer to it must
not outlive that. See the *Invariants* table in `ARCHITECTURE.md`.

### 4.2 Enums (tagged unions, exhaustive)
```
EnumDecl  ::= "enum" ident [ Generics ] "{" Variant ~ "," "}"
Variant   ::= ident [ "(" Type ~ "," ")" | "{" FieldList "}" ]
            | ident "=" IntLit                              // C-like discriminant
```

**"Exhaustive" in that heading is enforced.** It was aspirational for a long
time and the cost was silent: a `match` that omitted a variant compiled and
answered 0 for the missing case (and in statement position did nothing at all),
a pattern naming a DIFFERENT enum's variant matched on tag index alone, and a
variant pattern with more elements than the variant has fields read past the
value. The checker judges coverage over a pattern MATRIX now, so
`match (a, b)` over two enums and nested variant patterns are judged too, and
the diagnostic names an uncovered value:

| code | what |
|---|---|
| `E0318` | non-exhaustive `match`, with a witness it does not cover |
| `E0319` | unreachable arm (a duplicate, or one after a wildcard) |
| `E0321` | the pattern names no variant of the scrutinee's type — a typo, another enum's variant, or a bare name that reads as a variant and behaves as `_` |
| `E0322` | wrong field count or wrong variant shape in a pattern or a construction |
| `E0323` | refutable pattern in `let` |

A GUARDED arm never counts towards coverage: nothing here can know whether the
guard holds.

### 4.3 Components (ECS storage units)
```
ComponentDecl ::= "component" ident [ Generics ] "{" [ FieldList ] "}"
```
A `component` is structurally a struct but:
- It is registered in the world's component table (gets a stable `ComponentId`).
- Its instances are stored in a **dense chunked column per component type**: one
  `Store` per `ComponentId`, holding rows packed contiguously with a free list, a
  liveness byte per open query match, and a reverse index from entity to row. A
  query hands the compiled loop one base pointer per component and strides it.
  (This says "SoA per archetype, `@aos` to override" in the design. There are no
  archetypes: the words "archetype" and "SoA" appear nowhere in `aurora-runtime`
  or `aurora-codegen`, and `@aos` is one of the attributes that is accepted and
  ignored. `AUDIT.md` items 4, 19 and 23 are what the storage actually is.)
- It may carry replication attributes (`@replicated`, `@interp`, `@predict`), which
  are **accepted and ignored** — see the header of the netcode spec.
- It may **not** contain `~T` owned heap pointers unless tagged `@boxed`. Nothing
  enforces this, because nothing can build a `~T` value (§2.4).

### 4.4 Systems (scheduled functions over queries)
```
SystemDecl ::= "system" ident "(" [ SysParams ] ")" [ SysSched ] Block
SysParams  ::= SysParam ~ ","
SysParam   ::= ident ":" Type                  // resources: dt: Time, res: &mut Audio, etc.
SysSched   ::= "after" "(" Path ~ "," ")"
             | "before" "(" Path ~ "," ")"
             | "stage" "(" ident ")"            // e.g. stage(Update), stage(Render)
             | "run_if" "(" Path ")"            // a predicate; see below
```
The system body references components only through `query<...>` expressions (§5.4).
The scheduler computes each system's **access set** (which components are read vs
written, which resources are touched) from its query and param types, and runs
systems with disjoint write-sets in parallel — statically, no locks (§6.2).

**`run_if(cond)`** names a zero-argument function returning `bool`, re-evaluated
every time the system would be dispatched — once per frame for a frame stage, once
per simulation STEP for `stage(FixedUpdate)`. It is what makes a pause, a menu, or
a boss phase that disables a stage a property of the schedule rather than an `if`
at the top of a body, which is a branch on global state inside a system.

Three rules, all `E0317`. The condition takes no arguments and returns `bool`,
because it answers a question rather than computing one. And it may not WRITE:
component writes, `attach` and `detach` are all refused, because a condition runs
while the scheduler is deciding what to run, and one that mutated the world would
change the answer for the systems after it. Its READS are folded into the
system's access set, so the §6.2 proof still covers everything the system can
reach — a system whose condition reads what another system writes is ordered
against it exactly as if the body had read it.

### 4.5 Traits & impls (interfaces / behavior)
```
TraitDecl ::= "trait" ident [ Generics ] [ ":" TraitBound ] "{" { TraitItem } "}"
TraitItem ::= FnSig ";" | FnDecl                // default methods allowed
FnSig     ::= "fn" ident [Generics] "(" [Params] ")" [ "->" Type ]
ImplDecl  ::= "impl" [ Generics ] ( Path "for" )? Type [ WhereClause ]
              "{" { FnDecl | ConstDecl } "}"
```
Dispatch is **static (monomorphized) by default**. Dynamic dispatch is explicit via
`dyn Trait` (a fat pointer), used sparingly because it defeats inlining/SIMD.

### 4.6 Pipelines & shader stages (graphics as language)
```
PipelineDecl ::= "pipeline" ident "{" PipelineField ~ "," "}"
PipelineField ::= "vs"     ":" Path
                | "fs"     ":" Path
                | "cs"     ":" Path            // compute
                | "blend"  ":" BlendExpr
                | "depth"  ":" DepthExpr
                | "cull"   ":" ("." ident)
                | "topology" ":" ("." ident)
```
Shader entry points are normal `FnDecl`s with a stage attribute:
```
@vertex   fn vs(in: VertexIn) -> VertexOut { ... }
@fragment fn fs(in: VertexOut) -> Color    { ... }
@compute(workgroup = (8,8,1)) fn cs(id: GlobalId) { ... }
```
Bindings (`uniform`, `texture`, `buffer`) are **inferred from free variable usage**
inside shader functions and lifted into an auto-generated bind-group layout (§7.6).

---

## 5. Expressions & statements

### 5.1 Blocks (expression-oriented)
```
Block ::= "{" { Stmt } [ Expr ] "}"            // trailing Expr is block value
Stmt  ::= LetStmt | ExprStmt | DeferStmt | ";"
LetStmt   ::= "let" ["mut"] Pattern [ ":" Type ] [ "=" Expr ] ";"
ExprStmt  ::= Expr ";"  |  BlockExpr           // if/match/for/while/loop need no ";"
DeferStmt ::= "defer" Expr ";"                 // runs on scope exit (LIFO)
```

**NOT IMPLEMENTED: `defer`.** It parses and passes `check` — `aurorac check` on a
`main` containing `defer println("bye")` reports "ok: checked 1 item(s), no
errors" — and then the backend refuses the whole function: "`defer` is not
supported by the JIT". Nothing runs, which is at least loud; an accepted `defer`
that silently never fired would not be.

### 5.2 Expression grammar (precedence-climbing)
```
Expr        ::= Assign
Assign      ::= OrExpr [ AssignOp Assign ]
AssignOp    ::= "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "|=" | "&=" | "^="
OrExpr      ::= AndExpr   { "or"  AndExpr }
AndExpr     ::= CmpExpr   { "and" CmpExpr }
CmpExpr     ::= AddExpr   { ("=="|"!="|"<"|">"|"<="|">=") AddExpr }
AddExpr     ::= MulExpr   { ("+"|"-") MulExpr }
MulExpr     ::= UnaryExpr { ("*"|"/"|"%") UnaryExpr }
UnaryExpr   ::= ("-"|"not"|"!"|"&"|"&mut"|"~"|"*") UnaryExpr | PipeExpr
PipeExpr    ::= Postfix { "|>" Postfix }        // x |> f(a)  ==  f(x, a)
Postfix     ::= Primary { CallSuffix | IndexSuffix | FieldSuffix | RangeSuffix | "?" }
CallSuffix  ::= [ "::" "<" Type ~ "," ">" ] "(" [ Args ] ")"
IndexSuffix ::= "[" Expr "]"
FieldSuffix ::= "." ( ident | IntLit | Swizzle )
RangeSuffix ::= (".."|"..=") Expr
Swizzle     ::= /[xyzw]{1,4}/ | /[rgba]{1,4}/
Args        ::= Arg ~ ","
Arg         ::= [ ident ":" ] Expr              // named args allowed
Primary     ::= Literal | Path | "self" | "Self"
              | "(" Expr ")" | TupleExpr | ArrayExpr | StructLit
              | IfExpr | MatchExpr | ForExpr | WhileExpr | LoopExpr | Block
              | QueryExpr | RegionExpr | ArenaExpr | ClosureExpr | "unsafe" Block
```

**`!` and `not` are the same operator.** The table listed only `not`; `!x` was a
parse error, so the operator table and the parser disagreed about a spelling the
table itself implies (`!=` is there, `!T` is a query term). Both work now.

**`spawn` is not a production.** It was listed here as `SpawnExpr ::= "spawn" "("
Args ")"`, but `spawn(P { v: 1 })` parses as an ordinary call to the path `spawn`,
like `despawn`. There is no spawn expression and there never was one in the
parser.

Both forms work: `3 |> inc` is `inc(3)`, and `x |> f(a)` is `f(x, a)`.

> This entry used to read **PARTLY IMPLEMENTED**, and the diagnosis in it was
> right: both backends already desugared `x |> f(a)` to `f(x, a)`, and the
> CHECKER did not — it inferred the two halves separately, so `f` alone was
> counted as a call with one argument missing and the documented form was
> `error[E0312]`. The checker desugars it the same way now, which also means
> the pipeline form is argument-checked like the direct form instead of being
> the one call shape in the language that was checked by nothing.

### 5.3 Compound expressions
```
StructLit   ::= Path "{" [ FieldInit ~ "," ] [ ".." Expr ] "}"   // ..base spread
FieldInit   ::= ident [ ":" Expr ]                               // shorthand: { x } == { x: x }
ArrayExpr   ::= "[" [ Expr ~ "," ] "]" | "[" Expr ";" Expr "]"   // [v; n] repeat
TupleExpr   ::= "(" Expr "," [ Expr ~ "," ] ")"
ClosureExpr ::= "|" [ Param ~ "," ] "|" ( Expr | Block )
IfExpr      ::= "if" Expr Block { "else" "if" Expr Block } [ "else" Block ]
WhileExpr   ::= "while" Expr Block
LoopExpr    ::= "loop" Block
ForExpr     ::= "for" Pattern "in" Expr Block
MatchExpr   ::= "match" Expr "{" MatchArm ~ "," "}"
MatchArm    ::= Pattern [ "if" Expr ] "=>" ( Expr | Block )
RegionExpr  ::= "#" ("frame"|"level"|"perm"|ident) Expr   // allocate Expr in region
ArenaExpr   ::= "arena" ident [ ":" "#" ("frame"|"level"|"perm") ] Block
```

`RegionExpr` also takes the NAME of an arena in scope (`#tmp e`), which is the
whole point of `ArenaExpr` naming one.

`ArenaExpr` ends in `}` like every other block form, so it needs no `;` or newline
after it as a statement (§3.3) - it was the one block form the parser demanded a
separator after.

### 5.4 Query expressions (the ECS access primitive)
```
QueryExpr ::= "query" "<" QTerm ~ "," ">" [ "where" Expr ]
QTerm     ::= "&" Path             // read component
            | "&mut" Path          // write component
            | "Entity"             // the entity id
            | "?" "&"  Path        // parsed, REFUSED by check - see below
            | "?" "&mut" Path
            | "!" Path             // filter: NOT having component
            | "+" Path             // filter: must have (no data binding)
```
A `query<...>` is iterable (yields tuples in declaration order, minus filter-only
terms). The set of `Path`s with `&mut` is the system's **write set**; with `&` the
**read set**. These drive scheduling (§6.2) and are checked for self-conflict
(a single query may not contain both `&mut T` and `&T`/`&mut T` for the same `T`).
That self-conflict rule is a property of the query, so it is checked wherever one
is written, not only inside a system.

An optional term parses and is then refused with `E0316`. It bound a component the
entity may not carry, and the language has no way to ask whether it is there:
there is no `Option`, no `match` and no narrowing, so the binding would be a
pointer that is null exactly when the program most needs to know. Write the two
cases as two queries - one with `&T`, one with `!T` - which says the same thing
and is checkable today.

### 5.5 Patterns
```
Pattern   ::= "_" | Literal | ident [ "@" Pattern ]
            | Path [ "(" Pattern ~ "," ")" | "{" FieldPat ~ "," "}" ]
            | "(" Pattern ~ "," ")"
            | ".." 
FieldPat  ::= ident [ ":" Pattern ]
```

---

## 6. Static semantics — ECS

### 6.1 Component & system registration
Each `component` declaration introduces a distinct nominal type and a globally
unique `ComponentId` assigned at link time. `system` declarations are collected
into a scheduler graph at compile time.

### 6.2 Scheduling & data-race freedom (the core safety theorem)
For systems `S1`, `S2` in the same stage with access sets
`(R1, W1)` and `(R2, W2)`:

- They **may run in parallel** iff `W1 ∩ (R2 ∪ W2) = ∅` and `W2 ∩ (R1 ∪ W1) = ∅`.
- Otherwise an edge `S1 → S2` is added per declared `after`/`before`, or, absent an
  ordering, the compiler **emits an error** (`E0202`) demanding the programmer
  disambiguate.

An access set is what a system **reaches**, not what its body spells out: queries
inside the functions it calls count as its own, transitively. Otherwise moving a
query into a helper would silently remove it from the theorem, and two systems that
both write a component through helpers would be declared independent and run
concurrently over it.

**And a query is not the only way to touch component storage.** Everything that
creates or destroys rows is in the access set too, or the theorem would be proved
over a set that omits the largest writes in the language:

- `attach(e, C { .. })` and `spawn(C { .. })` **write** `C`: they create a row in
  a column another system may be iterating. `detach(e, C)` writes it by
  destroying one.
- `despawn(e)`, `world_clear()` and `scene_load(..)` **write every component**:
  which components an entity carries is not known statically, so they conflict
  with any system that touches any. `scene_save(..)` **reads every component**,
  and so conflicts with any system that writes one.

`spawn` used to contribute nothing, on the grounds that it mints an id no other
system can be holding. That is true of the id and false of the component: whether
the new entity is in a concurrent system's match set this frame or the next was
decided by which thread got there first.

Ordering is a partial order, not a set of adjacent pairs:

- `after`/`before` are **transitive**. `a after(b)` and `b after(c)` orders a
  against c, and no direct edge between them is required.
- They are **independent of declaration order**. `a after(b)` runs b first whether
  a is declared before or after b; each system is ranked one past the longest
  chain that must precede it.
- Declaration order remains the tie-break between conflicting systems that are
  ordered by nothing else — which is exactly the case `E0202` refuses to let you
  rely on.
- An ordering **cycle** is an error (`E0203`): it cannot be satisfied.
- A system that reaches the **frontend** is an error (`E0204`). Systems in one
  layer run on worker threads; the world and the simulation subsystems are
  routed to the thread that owns the program, but the window, framebuffer,
  font, audio mixer and GPU are not and never will be. Refused for every
  system, not only for ones that share a layer today - a lone system runs
  inline and works, and adding an unrelated second system would silently start
  it drawing into a worker's empty framebuffer. Draw from the frame instead:
  `run_systems()` first, then draw what the systems decided.
- Ordering does not compose across stages, since stages already run in sequence.

Because access sets are derived from `query<...>` types and from the structural
commands above, the compiler proves the absence of data races *without* a borrow
checker over component storage. This is the "safe where it's free" payoff:
parallelism is the default and it's sound.

### 6.2b Which clock a function runs on

A system declares its clock with its stage: `stage(FixedUpdate)` runs on the
simulation **tick**, anything else runs on the **frame**. A plain `fn` inherits
nothing, so the same helper can be reached from a fixed system and from a frame,
and until this rule existed nothing said so.

That matters because a frame runs *between* ticks and happens zero, one or
several times per tick depending on the frame rate. `tick_count()` read from a
frame is the last tick that **completed**, so a duration armed there is already
one tick old when the first fixed system sees it — and a function that
accumulates (`b.owed_x = b.owed_x + ox`) run once per frame instead of once per
tick returns a different number, with no clock anywhere in it.

**Inferred.** A function reached from both clocks that also **touches the world**
— writes a component, spawns, attaches, or calls a builtin that does — is refused
(`E0205`). A pure helper reached from both is not, and this is a soundness
argument rather than a judgement about whether the write matters: a function that
neither touches the world nor asks the time computes from its arguments alone, so
the caller's clock cannot change its answer. Measured on a real game: refusing
every dual-clock function flags 78, of which ~70 are getters and arithmetic;
refusing the world-touching ones flags 8.

**Declared.** Three attributes state a clock outright, and a declaration is
checked against the call graph rather than inferred from it:

| attribute | meaning | violation |
|---|---|---|
| `@tick` | reachable only from fixed systems | the frame reaches it (`E0206`) |
| `@frame` | reachable only from frame code | the tick reaches it (`E0206`) |
| `@anyclock` | reached from both on purpose, and idempotent | silences `E0205` for this function |

`@tick`/`@frame` are the only mechanism that catches a **pure** helper called
from the wrong clock, because there is nothing in such a body to give it away.
A declaration is a wall: colouring stops there, so the author gets one error at
the boundary they drew rather than one for everything behind it.

`@anyclock` is the opt-out and its population is visible debt — one grep says how
much of a program was argued out of the rule rather than fixed by it. It is
checked where it can be: `@anyclock` on a function that reads the clock is a
contradiction (`E0207`), as are two clock attributes at once and a clock
attribute on a system (whose stage already says).

**Reported, never refused.** Between the two sits an *ambiguous* tier: reached
from both clocks, touches nothing, but reads the clock or accumulates. Neither is
provably wrong — the HUD reads the clock to draw — so `aurorac clocks <file>`
prints them, along with the shortest **route** from each clock to every finding.
"Reached from both" is not actionable; `main -> scene::steer -> sim::owe_step`
names the caller to move.

### 6.2c One writer per component

`owns(C)` on a system declares it the **only** writer of component `C`:

```
system move() stage(FixedUpdate) owns(Motion) after(input_to_intents)
```

§6.2 proves two writers do not RACE. This says something stronger and simpler:
there is one writer, named, and everybody else reads. Two systems declaring
`owns` for one component is `E0209`; anything else that writes it is `E0213`.

It exists because the question underneath — *may a frame write simulation
state?* — has no answer without an owner. Inferring it needs an idempotence
judgement, and idempotence is not decidable from the syntax. Measured on a real
game, the inference flagged 32 frame-only writers of which 24 were correct as
written, could not see a read-modify-write split across a getter and a setter
(`owe(d) { set_x(get_x() + d) }` names the field in neither half), and reported
one defect once per level of the call chain. A declaration has none of those
failure modes.

Three things are **not** writes, each for a reason rather than for convenience:

| | Why |
|---|---|
| the owner's own helpers | ownership is about the WRITE, and a system that writes through three functions still wrote it; reachability from the owner is what tells a helper from a stranger |
| `spawn(C { .. })` | creating a row is not mutating one. Requiring the owner to also be the spawner would force every spawn through the system that runs the thing, and "which components is this entity born with" is `A requires B`'s question |
| a post to a `Held` or `Impulse` field | those types exist to carry a value from the frame to the tick (§`docs/04`). Writing one from the frame is the supported way to hand the owner an input, not a competing writer. Ownership constrains a component's PLAIN state |

Reading is never constrained. Dropping an `owns` is a legitimate answer and
means "§6.2's ordering rules apply to this component instead" — an owner is
unique or it is not an owner.

### 6.2d A system parameter is always 0

`run_systems()` dispatches a system with **no arguments**. Codegen binds every
parameter to the integer 0 and says so at the site it does it: *"params bound to
0 - no resource providers yet"*. There is no resource registry, so there is
nothing for a parameter to be bound to.

So **reading** a system parameter is `E0214`. It is a value nobody wrote, and
reading a FIELD of one does not compile at all - `system step(s: &mut Session) {
s.arena = 1 }` passed `check` and then failed codegen with "invalid field access
in JIT", which is the class §16 of `CONTRIBUTING` exists to make unspeakable.

**Declaring one and not reading it is fine**, and that is deliberate rather than
lenient: `(dt: Time)` as a marker on a system that never reads it is harmless and
widespread. For the tick's length use `tick_delta()`; for the frame's,
`frame_dt()`.

This is not a design statement about resources - it is an accurate report that
they are not implemented. When a provider exists, the rule narrows to parameters
no provider supplies.

### 6.3 Structural commands
- `spawn(c1, c2, ...)` → `Entity`. Component types must be distinct.
- `despawn(e)` removes the entity **immediately**. Measured: a system that
  despawns the only entity and then reads `entity_count()` in the same loop body
  reads `0`, not `1`.
- `attach(e, C { .. })` / `detach(e, C)` are likewise immediate.

Structural changes inside a system are **not** buffered — this section said they
were, and no command buffer exists. Iteration invalidation is made impossible a
different way, and the difference matters to anyone reasoning about it:

- **Rows never move.** A column is chunked and a removal vacates its row in place
  onto a free list, so a pointer the compiled loop was handed stays valid whether
  the column grows or shrinks. A swap-remove used to move a live entity's bytes
  under a pointer the loop was still going to use.
- **A dead entity is not visited.** Each open query frame carries one liveness
  byte per match; `despawn` and `detach` clear it in O(1) through the reverse
  index, and the loop tests it before the body.

So `despawn(e)` inside `for (e, m) in query<Entity, &mut M>` is safe, and it is
safe without deferring the effect. What you may NOT assume is that the world still
contains the entity for the rest of the stage. See `AUDIT.md` items 4, 19 and 23.

---

## 7. Static semantics — types & inference

### 7.1 Type syntax
```
Type      ::= Primitive | Path [ "<" Type ~ "," ">" ]
            | "~" Type                          // owned heap
            | "rc" "<" Type ">"                 // refcounted heap
            | "&" Type | "&mut" Type            // borrows
            | "[" Type [ ";" Expr ] "]"         // slice [T] (§8.5) / fixed array [T; N]
            | "(" Type ~ "," ")"                // tuple
            | "dyn" Path                         // trait object
            | "fn" "(" [Type ~ ","] ")" "->" Type
            | "Option" "<" Type ">" | "Result" "<" Type "," Type ">"
            | "Handle" "<" Type ">"              // opaque asset handle (copyable)
```

### 7.2 Inference algorithm
Aurora uses **local type inference with bidirectional checking**:
- `let x = e;` infers `x`'s type from `e` (synthesis mode).
- `let x: T = e;` checks `e` against `T` (checking mode), which propagates `T`
  inward — e.g. numeric literal default selection, struct-literal field types,
  empty-collection element types.
- Function signatures are **always fully annotated** (no whole-program inference);
  this keeps inference fast and errors local — essential for hot-reload latency.
- Generic calls infer type args from argument types; explicit `::<T>` overrides.

### 7.3 Value vs. owning vs. borrowing types
A type `T` is classified:
- **Copy** if it is a primitive, a `Handle<_>`, a `&_`, or an aggregate whose
  fields are all Copy. Copy types are duplicated on assignment/pass.
- **Move** if it (transitively) contains `~_` or `rc<_>` (note: `rc` clones the
  refcount rather than the payload — it is Move with a cheap clone via `.share()`).
- **Region-bound** if produced by a `RegionExpr`; carries an implicit region tag
  (§8.2) and may not escape its region.

### 7.4 Coercions
- `i32 → i64`, `f32 → f64` widening: **explicit only** (`as`), no implicit numeric
  coercion (prevents silent precision bugs in physics/netcode).

  This is now true of ARITHMETIC as well, and it was the one place it was not.
  `a + b` never unified two numerics of the same kind: it answered whichever
  operand happened to be concrete, in practice the left one, so with
  `a: f32, b: f64` the type of `a + b` depended on the operand ORDER —
  `takes_f32(a + b)` checked clean and then failed the codegen verifier, while
  `takes_f64(a + b)`, a correct program, was refused, and writing either as
  `b + a` swapped both verdicts. An unsuffixed literal still adapts to a
  concrete operand; two CONCRETE widths must match.
- `as` converts between SCALARS only — numeric widths, and `bool`/`char` through
  an integer (`E0326` otherwise). It used to ignore the operand's type entirely,
  so a struct cast to `i64` handed the program a heap address and an integer
  cast to a struct segfaulted, both from source containing no `unsafe`.
- `&mut T → &T` reborrow: implicit.
- `~T → &T` / `~T → &mut T`: implicit borrow of owned data.
- `T → Option<T>` via `Some`: not implicit; `none`/`some(x)` constructors.

### 7.5 Vector/matrix algebra typing
`VecN`/`MatN`/`Quat`/`Color` are builtin and overloaded:
- `VecN + VecN → VecN`, `VecN * f32 → VecN` (and `f32 * VecN`), componentwise `*`.
- `MatN * VecN → VecN`, `MatN * MatN → MatN`, `Quat * Quat → Quat`,
  `Quat * Vec3 → Vec3` (rotate).
- **Swizzles** type as: reading `n` lanes yields `VecN` (`n∈1..4`, where `Vec1==f32`);
  swizzle *assignment* (`v.xy = ...`) requires no repeated lane.
- These ops are intrinsics that lower to SIMD on CPU and native vector ops on GPU.

### 7.6 GPU sub-environment (shader typing)
A function reachable from a `@vertex`/`@fragment`/`@compute` entry is checked in
**GPU mode**, where:
- Allowed types: primitives, `VecN`/`MatN`, fixed arrays, structs of allowed types,
  `texture`, `sampler`, `buffer<T>`. **Disallowed:** `~T`, `rc<T>`, `str`, `dyn`,
  recursion, function pointers, heap allocation.
- Free variables of `texture`/`sampler`/`buffer`/`uniform`-typed bindings are
  collected to synthesize the bind-group layout; a `uniform` is any module-level
  `let` referenced from a shader fn.
- Control flow is unrestricted (the backend handles uniform vs. non-uniform), but
  the type checker forbids host-only intrinsics (file IO, spawn, query) — calling
  one from GPU code is a compile error with a "not available on GPU" diagnostic.

### 7.7 `comptime`
A `comptime` block/expression is evaluated by the compiler in a sandboxed
interpreter; its result is spl-iced in as a constant. Used for baking lookup
tables, validating asset paths, and generating specialized code. `comptime`
values must be Copy and may not reference runtime resources.

---

## 8. Static semantics — memory, regions & borrows

### 8.0 Aggregates are values
`struct`, `[T; N]`, tuples and `str` are **value types**. Every place a name is
bound to one, it gets its own storage:

| Written | Means |
|---|---|
| `let b = a` | `b` is a copy; writing either leaves the other alone |
| `b = a` | copies into `b`'s storage; `b` and `a` stay independent |
| `s.f = a`, `v[i] = a` | copies into the field / element |
| `fn f(p: T)` | `p` is the callee's own copy; `p.x = 1` does not reach the caller |
| `fn f(p: &mut T)` | `p` **is** the caller's storage; `p.x = 1` writes through |
| `fn f(p: &T)` | the caller's storage, read-only |
| `fn m(self)` | the receiver is a reference, so `c.bump()` can change `c` |

Sharing is never implicit: an out-parameter is spelled `&mut T` in the signature
and `&mut x` at the call, so both ends say so.

**`&T` / `&mut T` is a PARAMETER form, and only that.** The four rows above that
share are a `&`/`&mut` parameter, a `let` bound directly to `&x` / `&mut x`, and
a method's `self`. Anywhere else the marker is refused with **`E0223`** — a
return type, a struct/component field, an enum variant's field, an array or
tuple element, a `fn(..) -> &T` type, or a `const`. There is nothing behind it
in those positions: the generated code gives `&T` the same representation as
`T`, so a `-> &mut T` return goes through the aggregate-return path as a COPY
and a `&mut T` field is an inline nested aggregate. The signature would promise
sharing while the machine performed copying:

```aurora
fn passthru(p: &mut P) -> &mut P { p }      // E0223
let r = passthru(&mut b); r.x = 99          // ..b.x would still be 1

struct Holder { p: &mut P }                 // E0223
h.p.x = 99                                  // ..a.x would still be 1
```

A returned reference therefore cannot dangle in Aurora — not because a checker
proves it safe, but because it was never a reference.

```aurora
fn split(v: i64, out: &mut [i64; 2]) -> i64 {
    out[0] = v / 10
    out[1] = v - (v / 10) * 10
    1
}

let mut got: [i64; 2] = [0, 0]
split(47, &mut got)          // got == [4, 7]
```

Aggregates are held by pointer in the generated code; the copies are the moves
the compiler inserts, elided when the right-hand side is a temporary nothing else
can name (a literal, a constructor, a call result, a concatenation). `&x` /
`&mut x` on an aggregate IS that pointer; a scalar local lives in a register with
no address, so taking a reference to one is an error.

### 8.1 Ownership
- `~T` is a uniquely-owned heap box. Assigning/passing it **moves** it; the source
  binding is invalidated (use-after-move is a compile error). Dropped automatically
  at end of owning scope (deterministic destruction; `Drop` trait runs).
- `rc<T>` is reference-counted; `.share()` increments, drop decrements, payload
  freed at zero. No cycle collector — cycles are a (documented) leak; break them
  with `weak<T>`.

**PARTLY IMPLEMENTED: `~T`. NOT IMPLEMENTED: `rc<T>`, `weak<T>`, `.share()`.**

The MOVE CHECKER is real and is the half that matters: `aurora-check::moves`
tracks use-after-move (`E0400`), move-in-loop (`E0401`), consuming versus
borrowing contexts, reassignment revival and branch merging, for `~T` bindings —
and `fn f(p: ~P)` refuses a plain `P` with `E0300`. What is missing is any way to
BUILD one: `~e` passes `check` and the backend then refuses the function
("unsupported unary operator in JIT"), so no program can reach the move checker's
rules by running.

`rc(x)` is `E0313: unknown function 'rc'` and `x.share()` fails to compile in the
backend. `rc<T>` and `weak<T>` are accepted as type ANNOTATIONS and nothing
produces a value of either. Region-bound memory (§8.2) is the allocation strategy
that does ship, and it is the one the language is designed around.

### 8.2 Regions (the GC replacement)
Three built-in region lifetimes, ordered by outlivedness:
```
'perm  ⊐  'level  ⊐  'frame
```
- `#frame e` allocates a copy of `e` in the per-frame arena and yields a pointer
  to it; the storage lives until `region_reset(#frame)`.
- `#level e` allocates in the level arena, `#perm e` in the permanent one.
- `#frame [T; n]` allocates an array there; `#frame S { .. }` a struct.
- `#R T` is the TYPE of such a pointer: `fn take(s: #frame i64)` takes one.

Two more ways to get a region, both of which are just another `#R`:

```
arena tmp { .. }              // lexical: a mark on #frame, released at the brace
arena tmp : #level { .. }     // ..or on #level
arena Physics : #level        // an item: a region of its own, reset with #level
```

A LEXICAL arena is a mark on its parent region and a rewind at the closing brace,
so it costs two integers per entry, nests by construction, and a block inside a
loop does not accumulate. It is released on every path out, including a `return`
or a `break` from inside it - a scope that gives its memory back only on the
happy path is a leak with extra steps.

A NAMED arena declared as an item gets a region of its OWN, because it has to
outlive any single block; its reset follows its parent's, so `region_reset(#level)`
takes `Physics` with it and a subsystem never has to remember to reclaim itself.

`#tmp e` and `#Physics e` allocate from them. An arena name that is not in scope
is a compile error, not an allocation in some arbitrary region.

Each region is a chunked bump allocator, so an allocation is a pointer bump and
an address handed out never moves. Reclamation is per-region and O(1):

| Builtin | What |
|---|---|
| `region_alloc(r, bytes) -> i64` | raw bump allocation |
| `region_reset(r)` | give the whole region back, and every arena under it |
| `region_used(r) -> i64` | bytes currently allocated |
| `region_new(parent) -> i64` | declare a named arena that resets with `parent` |
| `region_named(site, parent) -> i64` | the region for a declared arena, made once |
| `region_mark(r) -> i64` | the bump position, for a scoped rewind |
| `region_release(r, mark)` | rewind to a mark |

**Reset is EXPLICIT.** It used to fire invisibly at `r3d_begin`, so a program
could neither say when its frame data died nor opt out - and a hidden reset is
how a dangling read becomes a mystery instead of a diagnostic. Released storage
is poisoned rather than merely rewound, so reading through a stale pointer is
obvious rubbish every time instead of the right answer until something else
allocates over it.

**The escape rule** is what makes the bulk reset safe, and it is checked: a value
in a shorter-lived region may not be stored inside a longer-lived one, because
the longer-lived data would outlive it. `aurora-check/src/regions.rs` walks
storage positions - struct fields, array and tuple elements, the value of a
region expression - and rejects the nesting.

Strings are interned rather than region-allocated, so a built string never
dangles regardless of which region is reset.
### 8.3 Borrow rules (scoped to owned/region memory only)
For `&T` / `&mut T` into `~T` or region memory, the classic discipline applies:
- Any number of `&T`, **or** exactly one `&mut T`, never both, over an overlapping
  lifetime.
- Borrows may not outlive their referent's region (enforced by §8.2).

Crucially, these rules **do not apply** to Copy value types (you pass copies) nor
to component access (governed by the scheduler's access-set disjointness, §6.2).
The result: the borrow checker is invisible in ~90% of gameplay code and only
appears when you deliberately reach for `~`/`rc`/raw references.

**What is actually enforced today**, so the paragraph above is not read as a
promise the compiler keeps. The aliasing discipline (one `&mut` or many `&`) is
NOT checked: nothing counts overlapping borrows. The outlives rule is enforced
for region memory by §8.2's checker, and it is *vacuous* for a stack local,
because a reference to one is not a pointer at all (§8.0). What closes the class
instead is a set of refusals, each of which removes a way for a value to name
storage that dies first:

| Refusal | What it removes |
|---|---|
| `E0220` | a capturing closure that escapes its frame |
| `E0221` | a slice stored where the array it borrows cannot follow (§8.5) |
| `E0222` | a slice returned out of the frame that owns its bytes (§8.5) |
| `E0223` | `&T`/`&mut T` outside a parameter or `self` (§8.0) |

The remaining pointer-carrying value shapes are accounted for: `str` interns its
bytes, so it may be stored and returned freely; an aggregate is copied at every
binding, so it carries no outside pointer to begin with.

### 8.5 Slices — `[T]`
`[T; N]` is an array — `N` elements, the length in the type. `[T]` is a
**slice**: a borrow of somebody else's array, carrying the length as data rather
than as a type. Written `[` Type `]`, with no `;` (§5.1's `Type` grammar).

An array coerces to a slice, one direction only, at exactly four positions — a
function argument, a `let` binding, a function's declared return type, and a
returned value:

```aurora
fn total(xs: [i64]) -> i64 { let mut s = 0; for x in xs { s = s + x }; s }

let a = [11, 22, 33]
total(a)                     // 66 - the array coerces at the argument
let xs: [i64] = a            // ..and at a let
```

> **NOT YET APPLIED BY THE COMPILER.** The rule above is the specified
> semantics, and it is written down in exactly one place: `InferCtx::coerce`
> in `aurora-types`, which implements it and is covered by its own tests. But
> nothing calls it: the type checker compares types through `unify`, which
> deliberately keeps a slice and an array distinct. So the example above does
> not compile today. Measured with the release binary, three of the four
> positions are refused with `E0300`:
>
> ```text
> total(a)             type mismatch in function argument:      expected `[i64]`, found `[{integer}; 3]`
> let xs: [i64] = a    type mismatch in let binding:            expected `[i64]`, found `[{integer}; 3]`
> fn view(a: &[i64; 3]) -> [i64] { a }
>                      type mismatch in function return value:  expected `[i64]`, found `&[i64; 3]`
> ```
>
> This is deliberate rather than an oversight. A slice is a fat `[ptr, len]`
> value and that representation does not exist yet, so a program accepted here
> could not be lowered correctly, and the compile error is the honest answer until
> the runtime half lands. `AUDIT.md` item 27 tracks it: step 1, `[T]` as a real
> slice, is half done. The escape rules below (`E0221`/`E0222`) are the half
> that IS in force, and they run today.

A slice may not stand in for an array anywhere: it has no static length, so
there would be nothing for the bounds check to be a check against.

**Where a slice may not go, and why it has to be that way.** A slice does not own
its bytes, and Aurora has no lifetimes to tie it to the array it borrows. So it
is allowed only where that array is guaranteed to outlive it — as a parameter,
as a local in the same frame as the array, and as a return value derived from a
parameter. Everywhere else is refused:

| Written | |
|---|---|
| `struct S { xs: [i64] }` | `E0221` — a field is storage the array cannot follow |
| `enum E { A([i64]) }` | `E0221` |
| `[[i64]; 4]`, `([i64], i64)` | `E0221` — an element of an aggregate is the same |
| `const C: [i64]` | `E0221` |
| `fn f() -> [i64] { let a = [1,2]; a }` | `E0222` — the array dies at the return |
| `fn f(a: [i64; 3]) -> [i64] { a }` | `E0222` — see below |

That last row is the one that surprises. A by-value `[T; N]` **parameter** is no
safer than a local: a parameter is a value (§8.0), so the callee copies the array
into its own frame at entry, and a slice of that copy dangles the instant the
callee returns. A returned slice must derive from a `[T]` parameter or from a
`&`/`&mut [T; N]` parameter — the two forms that name the *caller's* array.

`str` is not a precedent for storing a slice, although it is the same two-slot
shape. A string may be returned and kept forever because its bytes are
**interned** (§8.2), not because the shape is safe to escape.

The refusals look through everything that merely forwards a value — `(xs)`,
`{ .. ; xs }`, `unsafe { xs }`, `arena t { xs }`, both branches of an `if`, every
arm of a `match`, `#frame xs`, `xs?` — so no wrapper switches them off. Both
branches of an `if` must be safe, not one: the value is whichever branch ran.

**IMPLEMENTED: the static rules above (`E0221`, `E0222`) and the array-to-slice
coercion in the type checker. NOT YET IMPLEMENTED: the runtime representation.**
A slice still lowers to a zero-length array in the backend, so `len(xs)` answers
`0`, `for x in xs` runs no iterations and `xs[0]` aborts against a bound of `0`.
Until that lands, `[T]` is a type the front end understands and the backend does
not; use `[T; N]` in code that runs.

### 8.4 `unsafe`
`unsafe { ... }` permits: raw pointer deref, `extern` FFI calls, transmute,
manual region/lifetime assertions. The compiler trusts the programmer inside;
everything outside remains checked. C ABI: `extern "C" fn`.

FFI is `@extern fn hypot(x: f64, y: f64) -> f64`, which binds a C-ABI symbol and
needs no `unsafe` block around the call.

---

## 9. Worked example

**NOT IMPLEMENTED — this program does not compile.** It is here as the shape the
language is aiming at, and it was labelled "parses & type-checks under the above"
for a long time while `aurorac check` reported two errors on it. `App`, `Camera`,
`Transform`, `Mesh`, `Time` and `Quat` do not exist; `Handle<Mesh>` names a type
nothing can produce; `s.speed * dt` is `f32 * Time`, and there is no `Time` and no
coercion from one.

The same program in the Aurora that exists is
[`examples/spinner.aur`](../examples/spinner.aur): two systems over one component,
ordered because they conflict, and a frame that draws what they decided. It checks
clean and runs.

```aurora
use engine::{App, Camera, Transform, Mesh, load}

component Spinner { speed: f32 = 1.0 }
component Velocity { v: Vec3 }

system spin(dt: Time) stage(Update) {
    for (t, s) in query<&mut Transform, &Spinner> {
        t.rotate(Quat.y(s.speed * dt))      // f32 * Time -> f32 (Time coerces)
    }
}

system integrate(dt: Time) stage(Update) after(spin) {
    for (t, vel) in query<&mut Transform, &Velocity> {
        t.pos += vel.v * dt
    }
}

@vertex fn vs(in: VertexIn) -> VertexOut {
    VertexOut { clip: camera.view_proj * vec4(in.pos, 1.0), uv: in.uv }
}
@fragment fn fs(in: VertexOut) -> Color {
    texture(albedo, in.uv)                  // albedo: texture -> inferred binding
}

pipeline standard { vs, fs, depth: .less, cull: .back }

fn main() {
    let app = App.new("demo", 1280, 720)
    let cube: Handle<Mesh> = load("cube.glb")
    app.spawn(Transform.identity(), cube, Spinner { speed: 1.5 })
    app.spawn(Camera.perspective(60.0), Transform.at(0.0, 2.0, 5.0))
    app.run()
}
```

Notes the checker would verify here:
- `spin` (writes Transform) and `integrate` (writes Transform) **conflict** →
  `after(spin)` resolves the ordering; without it, a scheduling error is raised.
  This part is real, and `examples/game.aur` proves it both ways: with the
  `after` clause `aurorac check` is clean, and deleting that one clause gives
  `error[E0202]: systems 'integrate' and 'bounce' conflict on component
  'Position' but are not ordered`.
- `vs`/`fs` type-check in GPU mode; `camera`/`albedo` lift to bindings of pipeline
  `standard`.
- `cube` is a `Handle<Mesh>` (Copy), freely passed to `spawn`.

---

## 10. Open questions (resolve before freezing the grammar)

1. **Generics over const values** (`[T; N]` with `N` generic) — needed for
   fixed-size GPU arrays. Likely adopt const generics with `const N: u32`.
2. **Effect tracking for `defer`/`Drop` in GPU mode** — currently just banned.
3. **Macro/metaprogramming surface** beyond `comptime` — keep minimal; prefer
   `comptime` + derive-style attributes (`@derive(Serialize)`).
4. **String type story** — `str` is a `#`-region or `~`-owned UTF-8 slice; no GC'd
   string. Confirm interning strategy for asset paths.
