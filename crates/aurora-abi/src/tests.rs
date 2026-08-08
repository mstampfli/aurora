//! The table's own invariants, plus the ratchet that keeps it and
//! `docs/04-stdlib-and-builtins.md` from drifting apart.

use super::*;

/// Builtins that have no entry in `docs/04-stdlib-and-builtins.md` yet. This
/// list may only SHRINK: `documentation_debt_only_shrinks` fails both when a new
/// builtin is added without documentation and when an entry here becomes
/// documented but is not removed.
const UNDOCUMENTED: &[&str] = &[
    "json_set_str",
    "json_push_str",
    "sleep_ms",
    "phys3d_add_box_rot",
    "r3d_make_box_sized",
    "r3d_make_box_emissive",
    "r3d_camera_roll",
    "r3d_draw_quat",
    "r3d_draw_shield",
    "r3d_draw_on_joint",
    "r3d_anim_play_upper",
    "r3d_anim_aim_upper",
    "r3d_anim_seek_upper",
    "r3d_pose_bone",
    "r3d_clear_pose",
    "r3d_anim_stop_upper",
    "r3d_viewmodel",
    "ambience_volume",
    "ambience_stop",
    "net_serve",
    "save_settings",
    "load_settings",
    "net_leave",
    "net_set_name",
    "net_player_name_len",
    "net_player_name_char",
    "net_max_clients",
    "net_rejected",
    "net_connected",
    "net_dedicated",
    "net_cfg_set",
    "net_cfg_get",
    "net_set_bot_count",
    "net_set_bot",
    "net_set_bot_state",
    "net_set_bot_alive",
    "net_set_bot_meta",
    "net_set_bot_name",
    "net_bot_count",
    "net_set_object_count",
    "net_set_object",
    "net_object_count",
    "net_object_x",
    "net_object_y",
    "net_object_z",
    "net_set_object_rot",
    "net_object_qx",
    "net_object_qy",
    "net_object_qz",
    "net_object_qw",
    "net_set_object_vel",
    "net_object_vx",
    "net_object_vy",
    "net_object_vz",
    "net_set_fx_count",
    "net_set_fx",
    "net_fx_count",
    "net_fx_x",
    "net_fx_y",
    "net_fx_z",
    "net_fx_kind",
    "net_spawn_input_slot",
    "net_respawn_client",
    "net_impulse_input_slot",
    "net_push_impulse",
    "net_respawn_trigger_slot",
    "net_force_respawn",
    "net_server_hit_count",
    "net_server_hit_shooter",
    "net_server_hit_victim",
    "net_server_hit_x",
    "net_server_hit_y",
    "net_server_hit_z",
    "net_server_hits_clear",
    "net_push_kill",
    "net_kill_count",
    "net_kill_killer",
    "net_kill_victim",
    "net_kills_clear",
    "net_push_shot",
    "net_shot_count",
    "net_shot_shooter",
    "net_shot_field",
    "net_shot_weapon",
    "net_shots_clear",
    "net_push_boom",
    "net_boom_count",
    "net_boom_source",
    "net_boom_field",
    "net_booms_clear",
    "net_projectile_intent",
    "net_server_projectile_count",
    "net_server_projectile_shooter",
    "net_server_projectile_kind",
    "net_server_projectile_ox",
    "net_server_projectile_oy",
    "net_server_projectile_oz",
    "net_server_projectile_vx",
    "net_server_projectile_vy",
    "net_server_projectile_vz",
    "net_server_projectiles_clear",
    "net_set_player_meta",
    "net_hit_seq",
    "log",
    "draw_int",
    "play_noise",
    "audio_volume",
    "window_fullscreen",
    "audio_stop",
    "input_char",
];

#[test]
fn names_are_unique() {
    let mut seen = HashSet::new();
    for b in TABLE {
        assert!(seen.insert(b.name), "duplicate table row `{}`", b.name);
    }
    assert_eq!(seen.len(), TABLE.len());
}

#[test]
fn symbols_follow_the_naming_convention() {
    for b in TABLE {
        if b.kind.has_host_fn() {
            assert_eq!(
                b.symbol,
                format!("aurora_{}", b.name),
                "`{}` must be backed by `aurora_{}`",
                b.name,
                b.name
            );
        } else {
            assert_eq!(
                b.symbol, "",
                "inline builtin `{}` must have no symbol",
                b.name
            );
        }
    }
}

/// An inline row declares no CALL - no parameters, and (asserted next to the
/// symbol check above) no symbol, because codegen emits these rather than
/// calling a host function.
///
/// Its `ret` is a different thing and IS allowed: the type of the expression the
/// builtin produces, which is what the checker needs. That distinction used to
/// be missing - every inline row said `void` - so `char_at`'s result typed as
/// unknown, `str + char_at(..)` type-checked leniently, and codegen emitted a
/// pointer dereference of an integer. A segfault from a program `check` passed.
///
/// The four that stay `None` are genuinely overloaded: `abs`, `min`, `max` and
/// `clamp` each answer int OR float depending on their argument, and a single
/// declared type would be a guess. Unknown is the honest answer for those.
#[test]
fn inline_rows_declare_no_call() {
    for b in TABLE.iter().filter(|b| b.kind == Kind::Inline) {
        assert!(
            b.params.is_empty(),
            "inline builtin `{}` must have no parameters",
            b.name
        );
    }
}

/// A `scalar` row is lowered by coercing each argument to its declared type, so
/// a pointer parameter there would be lowered as a bare integer.
#[test]
fn scalar_rows_take_only_scalars() {
    for b in TABLE.iter().filter(|b| b.kind == Kind::Scalar) {
        assert!(
            !b.params.contains(&Ty::Ptr)
                && !b.params.contains(&Ty::Str)
                && !b.params.contains(&Ty::Arr)
                && !matches!(b.ret, Some(Ty::Ptr) | Some(Ty::Str) | Some(Ty::Arr)),
            "`{}` takes or returns something that is not a scalar, so it cannot use the scalar dispatch",
            b.name
        );
    }
}

/// A string or an array argument is SPELLED, never encoded as a raw pointer.
///
/// This is the invariant that stops the bug it replaced. `Str` used to be a
/// result convention only, so a string ARGUMENT was written `[Ptr, I64]` - and
/// so was an array, and so was an out-pointer next to a length. The table could
/// not tell them apart, which meant no backend could either: lowering a call
/// that takes a string needs to know it takes a string, so each backend carried
/// a HAND-WRITTEN LIST of which builtins those were. A row added without also
/// being added to the list compiled to "cannot find function `image_open`",
/// which is how this was found.
///
/// With `Str` and `Arr` in the table the lowering follows from the row and the
/// lists are gone. This keeps them gone: a bare `Ptr` parameter on a row Aurora
/// can call is allowed only for the handful of rows where a pointer is really
/// what the call site passes - an out-pointer it allocates, or a closure - and
/// that list may only ever SHRINK.
#[test]
fn a_string_or_array_argument_is_spelled_rather_than_encoded() {
    // Each of these takes a genuine machine pointer, not an Aurora value:
    //   net_recv, json_str, json_key, json_to_str - write their result through a
    //     caller-allocated out-pointer, so the pointer IS the argument.
    //   net_sim, net_serve, par_for - take a closure as a code pointer and an
    //     environment pointer.
    const RAW_POINTER_IS_THE_ARGUMENT: &[&str] = &[
        "net_recv",
        "json_str",
        "json_key",
        "json_to_str",
        "net_sim",
        "net_serve",
        "par_for",
        "read_file",
    ];
    for b in TABLE.iter().filter(|b| b.kind.is_aurora_visible()) {
        if b.params.contains(&Ty::Ptr) {
            assert!(
                RAW_POINTER_IS_THE_ARGUMENT.contains(&b.name),
                "`{}` declares a bare `Ptr` parameter. If that is a string say \
                 `Str`, if it is an array say `Arr` - spelling it out is what \
                 lets every backend lower the call without a list of names",
                b.name
            );
        }
    }
    // And the allowlist may only shrink: a name on it that no longer needs to be
    // is the reason a list like this rots into a permanent exemption.
    for name in RAW_POINTER_IS_THE_ARGUMENT {
        let b = lookup(name).expect("an allowlisted row must exist");
        assert!(
            b.params.contains(&Ty::Ptr),
            "`{name}` no longer takes a raw pointer - take it off the list"
        );
    }
}

/// `Str` as a RESULT is a caller-allocated out-pointer, and only the text
/// dispatch allocates that slot, so only a `text` row may return one.
#[test]
fn only_a_text_row_returns_str() {
    for b in TABLE {
        if b.ret == Some(Ty::Str) {
            // An INLINE row may also say `Str`, because it declares no call: no
            // host function is imported for it, so `abi_params` never turns the
            // result into a leading out-pointer and no slot is involved. What it
            // says is the type of the expression, for the checker - `str(n)` and
            // `substr(s, i, n)` produce strings and the compiler should know it.
            assert!(
                b.kind == Kind::Text || b.kind == Kind::Inline,
                "`{}` returns Str but is neither a text nor an inline row",
                b.name
            );
        }
        assert_ne!(b.ret, Some(Ty::Arr), "`{}` cannot return an array", b.name);
    }
}

/// A `Str` or `Arr` argument occupies two ABI slots - the address and the
/// length - and `abi_params` is the one place that expansion happens. This pins
/// it, and pins `arity` counting such an argument ONCE.
#[test]
fn a_two_slot_argument_expands_to_exactly_its_slots() {
    for b in TABLE {
        let want: Vec<Ty> = b
            .params
            .iter()
            .flat_map(|t| match t {
                Ty::Str | Ty::Arr => vec![Ty::Ptr, Ty::I64],
                other => vec![*other],
            })
            .collect();
        let got = b.abi_params();
        let got = if b.ret == Some(Ty::Str) {
            assert_eq!(
                got.first(),
                Some(&Ty::Ptr),
                "`{}` returns Str, so its slots must lead with the out-pointer",
                b.name
            );
            got[1..].to_vec()
        } else {
            got
        };
        assert_eq!(
            got, want,
            "`{}` does not expand to its declared slots",
            b.name
        );
        if let Some(n) = b.arity() {
            assert_eq!(
                n,
                b.params.iter().filter(|t| **t != Ty::Ptr).count(),
                "`{}` counts a two-slot argument more than once",
                b.name
            );
        }
    }
}

#[test]
fn lookup_finds_every_row() {
    for b in TABLE {
        assert_eq!(lookup(b.name), Some(b), "lookup missed `{}`", b.name);
    }
    assert_eq!(lookup("definitely_not_a_builtin"), None);
}

#[test]
fn builtin_names_agree_with_is_builtin() {
    for b in TABLE {
        assert_eq!(
            is_builtin(b.name),
            b.kind.is_aurora_visible(),
            "`{}` ({:?}) is misreported by is_builtin",
            b.name,
            b.kind
        );
    }
    assert!(!is_builtin("definitely_not_a_builtin"));
    let names: HashSet<&str> = builtin_names().iter().copied().collect();
    assert_eq!(names.len(), builtin_names().len(), "duplicate builtin name");
}

#[test]
fn scalar_sig_matches_the_table() {
    for b in TABLE {
        match scalar_sig(b.name) {
            Some((p, r)) => {
                assert_eq!(b.kind, Kind::Scalar);
                assert_eq!(p, b.params);
                assert_eq!(r, b.ret);
            }
            None => assert_ne!(b.kind, Kind::Scalar, "`{}` lost its signature", b.name),
        }
    }
}

// ---------------------------------------------------------------------------
// Documentation ratchet
// ---------------------------------------------------------------------------

const DOC: &str = include_str!("../../../docs/04-stdlib-and-builtins.md");

/// Names documented in `docs/04-stdlib-and-builtins.md`, and the argument counts
/// the docs give for them.
///
/// The reference writes a builtin inside a code span, either alone
/// (`` `net_leave` ``), with its arguments (`` `net_fire(ox,oy,oz, dx,dy,dz, weapon)` ``),
/// or as a slash-joined family sharing a prefix and one argument list
/// (`` `phys3d_x/y/z(h)` ``, `` `json_set_num/str/bool(h, key, v)` ``). Anything
/// that does not resolve to a table row is ignored, so prose is harmless.
fn documented() -> (HashSet<&'static str>, HashMap<&'static str, usize>) {
    let mut names = HashSet::new();
    let mut arity: HashMap<&'static str, usize> = HashMap::new();
    for span in code_spans(DOC) {
        let mut rest = span;
        while let Some(start) = rest.find(|c: char| c.is_ascii_alphabetic() || c == '_') {
            let tail = &rest[start..];
            let end = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '/'))
                .unwrap_or(tail.len());
            let (group, after) = tail.split_at(end);
            let args = arg_count(after);
            for name in expand_family(group) {
                names.insert(name);
                if let Some(n) = args {
                    arity.insert(name, n);
                }
            }
            rest = after;
        }
    }
    (names, arity)
}

/// The contents of every `` `..` `` span in `md`.
fn code_spans(md: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut rest = md;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        match rest.find('`') {
            Some(close) => {
                spans.push(&rest[..close]);
                rest = &rest[close + 1..];
            }
            None => break,
        }
    }
    spans
}

/// The number of comma-separated arguments in a leading `(..)`, if `s` starts
/// with one. An empty list is zero arguments; an elided one (`(...)`) is unknown.
fn arg_count(s: &str) -> Option<usize> {
    let inner = s.strip_prefix('(')?.split(')').next()?;
    if inner.contains("..") {
        return None;
    }
    if inner.trim().is_empty() {
        return Some(0);
    }
    Some(inner.split(',').count())
}

/// Expand a slash-joined family such as `phys3d_x/y/z` or
/// `phys3d_apply_force/apply_torque` into the table names it refers to. Each
/// alternative is tried whole, then under the first alternative's prefix (up to
/// its last `_`, then up to its first `_`); only names that exist in the table
/// are kept, so an unrelated `a/b` in prose expands to nothing.
fn expand_family(group: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut parts = group.split('/');
    let Some(head) = parts.next() else { return out };
    if let Some(b) = lookup(head) {
        out.push(b.name);
    }
    let prefixes = [
        &head[..head.rfind('_').map(|i| i + 1).unwrap_or(0)],
        &head[..head.find('_').map(|i| i + 1).unwrap_or(0)],
    ];
    for alt in parts {
        let mut candidates = vec![alt.to_string()];
        for p in prefixes {
            candidates.push(format!("{p}{alt}"));
        }
        for c in candidates {
            if let Some(b) = lookup(&c) {
                out.push(b.name);
                break;
            }
        }
    }
    out
}

#[test]
fn documentation_debt_only_shrinks() {
    let (documented, _) = documented();
    let missing: Vec<&str> = builtin_names()
        .iter()
        .copied()
        .filter(|n| !documented.contains(n))
        .collect();
    let allowed: HashSet<&str> = UNDOCUMENTED.iter().copied().collect();

    let new: Vec<&str> = missing
        .iter()
        .copied()
        .filter(|n| !allowed.contains(n))
        .collect();
    assert!(
        new.is_empty(),
        "{} builtin(s) have no entry in docs/04-stdlib-and-builtins.md: {:?}\n\
         Document them, or (only if you must) add them to UNDOCUMENTED.",
        new.len(),
        new
    );

    let missing_set: HashSet<&str> = missing.iter().copied().collect();
    let now_documented: Vec<&str> = UNDOCUMENTED
        .iter()
        .copied()
        .filter(|n| !missing_set.contains(n))
        .collect();
    assert!(
        now_documented.is_empty(),
        "{:?} are documented now - remove them from UNDOCUMENTED so the debt cannot grow back.",
        now_documented
    );

    let stale: Vec<&str> = UNDOCUMENTED
        .iter()
        .copied()
        .filter(|n| lookup(n).is_none())
        .collect();
    assert!(stale.is_empty(), "UNDOCUMENTED names no builtin: {stale:?}");
}

/// The bug that started all of this: `net_fire` grew a `weapon` parameter and
/// the documented call kept six arguments. `Builtin::arity` is the number of
/// arguments a call site passes, for every kind whose call the table fully
/// describes, so the docs can be checked against the table directly.
#[test]
fn documented_arity_matches_the_table() {
    let (_, doc_arity) = documented();
    let mut wrong = Vec::new();
    let mut checked = 0;
    for b in TABLE.iter().filter(|b| b.kind.is_aurora_visible()) {
        let (Some(want), Some(&n)) = (b.arity(), doc_arity.get(b.name)) else {
            continue;
        };
        checked += 1;
        if n != want {
            wrong.push(format!(
                "{} documented with {n} args, table has {want}",
                b.name
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "docs/04-stdlib-and-builtins.md disagrees with the table:\n{}",
        wrong.join("\n")
    );
    // A parser that silently stopped matching would pass vacuously.
    assert!(
        checked > 100,
        "only {checked} builtins had a documented argument list"
    );
}

// ---------------------------------------------------------------------------
// The same ratchet, over the code a reader COPIES
// ---------------------------------------------------------------------------

/// Every file that shows Aurora code, and its text.
///
/// `documented_arity_matches_the_table` reads inline `` `..` `` spans in
/// `docs/04` alone, and that is not where a reader gets code from. `README.md:87`
/// showed `r3d_anim_play(hero, 0, 1, 1.0)` - four arguments against a row that
/// takes five - through the whole life of that test, because the test does not
/// read README and does not read fenced blocks. `aurorac check` did not catch it
/// either (builtin call arity is unchecked), so the only diagnostic was
/// "cannot find function `r3d_anim_play`" from the backend at run time.
const CODE_DOCS: &[(&str, &str)] = &[
    ("README.md", include_str!("../../../README.md")),
    ("ARCHITECTURE.md", include_str!("../../../ARCHITECTURE.md")),
    ("CONTRIBUTING.md", include_str!("../../../CONTRIBUTING.md")),
    (
        "docs/01-grammar-and-types.md",
        include_str!("../../../docs/01-grammar-and-types.md"),
    ),
    (
        "docs/02-netcode-replication.md",
        include_str!("../../../docs/02-netcode-replication.md"),
    ),
    (
        "docs/03-implementation-roadmap.md",
        include_str!("../../../docs/03-implementation-roadmap.md"),
    ),
    ("docs/04-stdlib-and-builtins.md", DOC),
    (
        "docs/PRIMITIVES.md",
        include_str!("../../../docs/PRIMITIVES.md"),
    ),
];

/// The body of every fenced block whose language is `aurora` or unlabelled.
///
/// Shell blocks are excluded on purpose: `aurorac run examples/showcase.aur` is
/// not a call site, and a heuristic that read it as one would have to be taught
/// exceptions, which is how a checker starts lying.
fn fenced_aurora_blocks(md: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = md;
    while let Some(open) = rest.find("```") {
        let after = &rest[open + 3..];
        let (info, body_start) = match after.find('\n') {
            Some(i) => (after[..i].trim(), i + 1),
            None => break,
        };
        let body = &after[body_start..];
        let end = match body.find("```") {
            Some(i) => i,
            None => break,
        };
        if info.is_empty() || info == "aurora" {
            out.push(&body[..end]);
        }
        rest = &body[end + 3..];
    }
    out
}

/// Every `name(..)` call in `src`, with the number of TOP-LEVEL arguments.
///
/// String literals and comments are skipped, nesting is tracked, and a call whose
/// argument list is elided (`..`) is reported as unknown rather than as some
/// number - `triangle(/* ... */)` must not be read as one argument. A `fn name(`
/// is a definition and not a call.
fn calls_in(src: &str) -> Vec<(&str, Option<usize>)> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                if i < b.len() && b[i] == b'(' && !is_definition(src, start) {
                    out.push((&src[start..i], top_level_args(src, i)));
                }
            }
            _ => i += 1,
        }
    }
    out
}

/// Is the identifier at `start` the name in a `fn NAME(..)` declaration?
fn is_definition(src: &str, start: usize) -> bool {
    let before = src[..start].trim_end();
    let Some(head) = before.strip_suffix("fn") else {
        return false;
    };
    head.chars()
        .next_back()
        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
}

/// The number of top-level, comma-separated arguments of the call whose `(` is at
/// `open`; `None` if the list is elided or unterminated.
fn top_level_args(src: &str, open: usize) -> Option<usize> {
    let b = src.as_bytes();
    let mut depth = 0i32;
    let mut commas = 0usize;
    let mut any = false;
    let mut elided = false;
    let mut i = open;
    while i < b.len() {
        match b[i] {
            b'"' => {
                any = true;
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
                elided = true;
                continue;
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                if depth > 1 {
                    any = true;
                }
            }
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return if elided {
                        None
                    } else if any {
                        Some(commas + 1)
                    } else {
                        Some(0)
                    };
                }
            }
            b',' if depth == 1 => commas += 1,
            b'.' if i + 1 < b.len() && b[i + 1] == b'.' => {
                elided = true;
                any = true;
            }
            c if !c.is_ascii_whitespace() => any = true,
            _ => {}
        }
        i += 1;
    }
    None
}

/// A builtin call written in a fenced code block, anywhere in the docs, passes
/// the number of arguments its table row takes.
///
/// This is the half of the `net_fire` rule that was missing: the inline-span
/// checker reads the reference's own tables, where the signature is written down
/// once and is therefore usually right, and never reads the SAMPLE PROGRAMS,
/// which is what a reader actually copies.
#[test]
fn every_builtin_call_in_the_docs_passes_the_right_arguments() {
    let mut wrong = Vec::new();
    let mut checked = 0;
    for (file, md) in CODE_DOCS {
        for block in fenced_aurora_blocks(md) {
            for (name, args) in calls_in(block) {
                let (Some(b), Some(n)) = (lookup(name), args) else {
                    continue;
                };
                let Some(want) = b.arity() else { continue };
                if !b.kind.is_aurora_visible() {
                    continue;
                }
                checked += 1;
                if n != want {
                    wrong.push(format!(
                        "{file}: `{name}` called with {n} arg(s), table has {want}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "a sample program in the docs calls a builtin wrongly:\n{}",
        wrong.join("\n")
    );
    // The control. If the block extractor or the call scanner stopped matching,
    // this test would pass by reading nothing - which is exactly how README:87
    // survived.
    assert!(
        checked > 20,
        "only {checked} builtin calls were found in the docs' code blocks - the \
         scanner has stopped seeing them"
    );
}

/// One call a reader can see in a snippet: its name, and how many arguments it
/// was passed - `None` where the list is elided rather than empty.
type ScannedCall<'a> = (&'a str, Option<usize>);

/// The scanner itself, on inputs whose right answer is written here rather than
/// derived from the docs.
///
/// A checker whose parser is wrong reports nothing and looks green, so the parser
/// gets its own cases: nesting, string literals holding commas and parentheses,
/// comments, an elided list, a definition, and a call split over two lines.
#[test]
fn the_call_scanner_counts_what_a_reader_sees() {
    let cases: &[(&str, &[ScannedCall])] = &[
        ("f()", &[("f", Some(0))]),
        ("f(1)", &[("f", Some(1))]),
        ("f(1, 2, 3)", &[("f", Some(3))]),
        (
            "draw_text(8, 8, \"a, b) c\", 28, rgb(1, 2, 3))",
            &[("draw_text", Some(5)), ("rgb", Some(3))],
        ),
        ("triangle(/* ... */)", &[("triangle", None)]),
        ("f(x) // g(1, 2)\n", &[("f", Some(1))]),
        ("fn f(a: i64, b: i64) -> i64 { g(a) }", &[("g", Some(1))]),
        ("f(\n    1,\n    2\n)", &[("f", Some(2))]),
        ("f([1, 2], 3)", &[("f", Some(2))]),
        ("for i in 1..=12 { f(i) }", &[("f", Some(1))]),
    ];
    for (src, want) in cases {
        let got = calls_in(src);
        assert_eq!(&got[..], *want, "scanning {src:?}");
    }
}

/// `AUDIT.md`'s status table is ONE table, numbered from 1 with no gaps and no
/// duplicates.
///
/// The file's own rule is that this table is authoritative when it disagrees with
/// the section an item sits under. It cannot be, if a number names two things -
/// and it did: two areas each started their block at 28, so "item 33" was both a
/// leaked character recipe and a weapon chosen by the attacker, and ten rows had
/// been appended UNDER a later heading rather than into the table, where they
/// render as loose text and no reader would look for them.
///
/// Checked here because this is where the repo's other document ratchets live,
/// and because the failure is invisible: two tables that both look fine.
#[test]
fn the_audit_status_table_is_one_numbered_table() {
    const AUDIT: &str = include_str!("../../../AUDIT.md");
    let mut numbers = Vec::new();
    let mut stray = Vec::new();
    let mut in_table = false;
    let mut table_done = false;
    for line in AUDIT.lines() {
        if line.starts_with("| # | what | state |") {
            in_table = true;
            continue;
        }
        let row = line
            .strip_prefix("| ")
            .and_then(|r| r.split('|').next())
            .map(str::trim)
            .and_then(|n| n.parse::<usize>().ok());
        match row {
            Some(n) if in_table && !table_done => numbers.push(n),
            Some(n) => stray.push(n),
            None => {
                // A blank line or a heading ends the table; a `|---|` separator
                // and the header line do not.
                if in_table && !line.starts_with('|') && !line.trim().is_empty() {
                    table_done = true;
                }
            }
        }
    }
    assert!(
        stray.is_empty(),
        "AUDIT.md rows {stray:?} are outside the status table - a row appended under \
         a later heading is not in the table that the file says is authoritative"
    );
    assert!(
        numbers.len() > 40,
        "only {} rows found in AUDIT.md's status table - the extractor has stopped \
         seeing it and this test is vacuous",
        numbers.len()
    );
    let mut sorted = numbers.clone();
    sorted.sort_unstable();
    let dups: Vec<usize> = sorted
        .windows(2)
        .filter(|w| w[0] == w[1])
        .map(|w| w[0])
        .collect();
    assert!(
        dups.is_empty(),
        "AUDIT.md numbers {dups:?} name more than one defect. One number, one defect: \
         take the next free number, which is {}",
        sorted.last().copied().unwrap_or(0) + 1
    );
    let want: Vec<usize> = (1..=numbers.len()).collect();
    assert_eq!(
        sorted, want,
        "AUDIT.md's status table must be contiguous from 1 - a gap is an item that \
         was deleted rather than moved to a state"
    );
    // And every `### N.` heading names a row that exists, so a section cannot
    // describe an item the table has never heard of.
    let mut orphans = Vec::new();
    for line in AUDIT.lines() {
        let Some(rest) = line.strip_prefix("### ") else {
            continue;
        };
        let head: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(n) = head.parse::<usize>() {
            if !numbers.contains(&n) {
                orphans.push(n);
            }
        }
    }
    assert!(
        orphans.is_empty(),
        "AUDIT.md has `### N.` sections for items {orphans:?}, which have no row in \
         the status table"
    );
}

/// A finding written into AUDIT.md must carry a NUMBER, or say it is not a defect.
///
/// `the_audit_status_table_is_one_numbered_table` guards the table's shape -
/// strays, duplicates, gaps, and `### N.` headings with no row. Every one of
/// those questions is about entries that ALREADY HAVE A NUMBER. It cannot see a
/// finding that never got one, and NINE had accumulated as plain `## Heading`
/// sections: the entry-point `check` inconsistency, the predicate types, the
/// `Bool` printed two ways, the unchecked `where` filter, the ungreppable
/// builtin-table consumer, and four more.
///
/// The file opens by calling the table authoritative. A finding that is not in
/// it is therefore invisible to the one place that is supposed to say where
/// everything stands - which is the same defect the audit keeps recording about
/// the code: a check whose blind spot is exactly where the problem sits.
///
/// So an `## ` heading must be one of three things, and nothing else:
///   * a structural section - `FIXED`, `IN FLIGHT`, `OPEN ...`
///   * explicitly `NOT A DEFECT` - a process note or a worklist
///   * about an item that HAS a number, which it names
#[test]
fn every_audit_finding_is_numbered_or_says_it_is_not_a_defect() {
    const AUDIT: &str = include_str!("../../../AUDIT.md");
    let rows: Vec<usize> = AUDIT
        .lines()
        .filter_map(|l| {
            l.strip_prefix("| ")
                .and_then(|r| r.split('|').next())
                .map(str::trim)
                .and_then(|n| n.parse::<usize>().ok())
        })
        .collect();
    assert!(rows.len() > 40, "the status table stopped parsing");

    let structural = ["FIXED", "IN FLIGHT", "OPEN", "NOT A DEFECT"];
    let mut unnumbered = Vec::new();
    for line in AUDIT.lines() {
        let Some(h) = line.strip_prefix("## ") else {
            continue;
        };
        if structural.iter().any(|s| h.starts_with(s)) {
            continue;
        }
        // Naming an item that exists is enough: `Item 1 REOPENED`, `AUDIT 6 ...`,
        // and the group headings like `(39-48)` are all about numbered entries.
        let names_an_item = h
            .split(|c: char| !c.is_ascii_digit())
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<usize>().ok())
            .any(|n| rows.contains(&n));
        if !names_an_item {
            unnumbered.push(h.to_string());
        }
    }
    assert!(
        unnumbered.is_empty(),
        "AUDIT.md has finding(s) with no number:\n  {}\n\
         The table at the top is what this file calls authoritative, so a finding \
         outside it is one nothing tracks. Give it the next free number, a row, \
         and a `### N.` heading - or, if it is a process note or a worklist rather \
         than a defect, start the heading with `NOT A DEFECT`.",
        unnumbered.join("\n  ")
    );
}

/// The libm calls are exactly these ten, and the SHAPE identifies them.
///
/// `aurora-codegen` used to carry this list by hand to decide which builtins are
/// host calls into libm, plus a second list deciding which take two arguments.
/// It selects on the row now - `special`, every parameter `F64`, returns `F64` -
/// so adding a transcendental is one table row rather than a row and two edits
/// in a backend, and forgetting the edits would have compiled the call at the
/// wrong float width with no diagnostic.
///
/// This is where the membership is STATED, because a predicate that quietly
/// starts matching a new row is the failure the name list at least made visible.
/// The names here are the manual's, not the code's.
#[test]
fn transcendental_rows_are_exactly_the_libm_calls() {
    let expected = [
        "sin", "cos", "tan", "pow", "log", "exp", "atan2", "acos", "asin", "atan",
    ];
    let mut found: Vec<&str> = builtin_names()
        .iter()
        .copied()
        .filter(|n| {
            lookup(n).is_some_and(|b| {
                b.kind == Kind::Special
                    && b.ret == Some(Ty::F64)
                    && !b.params.is_empty()
                    && b.params.iter().all(|t| *t == Ty::F64)
            })
        })
        .collect();
    found.sort_unstable();
    let mut want: Vec<&str> = expected.to_vec();
    want.sort_unstable();
    assert_eq!(
        found, want,
        "the `special` + all-F64 + returns-F64 shape no longer picks out exactly \
         the libm calls. aurora-codegen lowers whatever this matches as a host \
         call into libm, so a new row of this shape would be lowered as one - \
         either give it a different signature or teach the backend about it."
    );

    // And each one's arity comes from the row, which is what the backend now
    // reads instead of a second hand-written list.
    for n in expected {
        let b = lookup(n).expect("declared above");
        let want_args = if n == "pow" || n == "atan2" { 2 } else { 1 };
        assert_eq!(
            b.params.len(),
            want_args,
            "`{n}` takes {want_args} argument(s)"
        );
    }
}

// --- the Home column, pinned with its reasons --------------------------------
//
// `Home` cannot be derived from a signature. `play_music(i64, i64)` and
// `music_volume(i64)` have the same shape and different answers, and the one
// that is wrong fails SILENTLY: a worker sees a freshly zeroed copy of a
// thread_local, and "nothing there" is a legal answer every caller already
// handles. Four rows sat in the shared set for exactly that reason - measured, a
// system calling `play_music(bed, 100)` left the owner's `music_now()` at -1 and
// `music_starts()` at 0, and reported success.
//
// So the fact lives here, as data, with the reason attached: WHICH STATE the row
// reaches, and therefore which `Home` it must have. Three things then cannot
// happen quietly:
//
//   * a row that reaches a thread_local is declared `shared`   -> RED
//   * a classified row's `Home` is flipped                     -> RED
//   * a NEW row joins one of these families unclassified       -> RED
//
// The last is the one that matters most, because that is how the four got there.

/// Which state a row reaches, which is what decides its [`Home`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reaches {
    /// A `thread_local!` in `aurora-runtime`, or `aurora-audio`'s per-thread
    /// cpal `STREAM`, that no `ParWorld` cell routes. MUST be [`Home::Owner`]:
    /// on a worker it is a private, empty copy.
    ThreadLocal,
    /// Only `aurora-audio`'s process-global `MIXER` (a `OnceLock<Mutex<..>>`),
    /// which every thread genuinely shares. Either `Home` is sound; `owner` is
    /// the stricter one and several rows take it because the Home doc calls the
    /// mixer frontend state. Pinned so a change is deliberate rather than drift.
    MixerOnly,
}

/// `(name, what it reaches, the Home it must have, why)`.
///
/// The "why" is not decoration: it is the only thing that lets the next person
/// tell a deliberate `owner` from a copied one.
const HOME_REASONS: &[(&str, Reaches, Home, &str)] = &[
    // The decoded-sound table, SOUNDS.
    (
        "load_sound",
        Reaches::ThreadLocal,
        Home::Owner,
        "inserts into SOUNDS, and calls aurora_audio::device_rate() which starts the per-thread cpal STREAM",
    ),
    (
        "sound_free",
        Reaches::ThreadLocal,
        Home::Owner,
        "removes from SOUNDS and clears MUSIC_NOW when it named the freed bed",
    ),
    (
        "sound_alive",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads SOUNDS; on a worker every handle would answer 0",
    ),
    (
        "play_sound_handle",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through SOUNDS, then bumps SOUND_PLAYS and SOUND_LAST",
    ),
    (
        "play_sound_handle_at",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through SOUNDS, then bumps SOUND_PLAYS and SOUND_LAST",
    ),
    (
        "play_music",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through SOUNDS, writes MUSIC_NOW and MUSIC_STARTS, and play_loop starts the per-thread cpal STREAM",
    ),
    (
        "play_ambience",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through SOUNDS, and play_loop starts the per-thread cpal STREAM",
    ),
    (
        "music_stop",
        Reaches::ThreadLocal,
        Home::Owner,
        "writes MUSIC_NOW",
    ),
    (
        "audio_plays",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads SOUND_PLAYS",
    ),
    (
        "audio_last_sound",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads SOUND_LAST",
    ),
    (
        "music_now",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads MUSIC_NOW",
    ),
    (
        "music_starts",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads MUSIC_STARTS",
    ),
    (
        "audio_capture_save",
        Reaches::ThreadLocal,
        Home::Owner,
        "drains the AUDIO_CAP capture buffer",
    ),
    (
        "audio_listener",
        Reaches::ThreadLocal,
        Home::Owner,
        "writes the LISTENER pose that spatialize() reads",
    ),
    (
        "play_sound",
        Reaches::ThreadLocal,
        Home::Owner,
        "synthesizes into the AUDIO_CAP capture buffer as well as the mixer",
    ),
    (
        "play_sound_at",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads the LISTENER pose and writes AUDIO_CAP",
    ),
    (
        "play_wav",
        Reaches::ThreadLocal,
        Home::Owner,
        "decodes and calls aurora_audio::play_mixed, which starts the per-thread cpal STREAM",
    ),
    // The measured-image table, IMAGES.
    (
        "image_open",
        Reaches::ThreadLocal,
        Home::Owner,
        "inserts into IMAGES",
    ),
    (
        "image_width",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES; on a worker the handle would abort as unknown",
    ),
    (
        "image_height",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES",
    ),
    (
        "image_pixel",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES",
    ),
    (
        "image_mean_luma",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES",
    ),
    (
        "image_diff",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES, twice",
    ),
    (
        "image_samples",
        Reaches::ThreadLocal,
        Home::Owner,
        "resolves through IMAGES",
    ),
    (
        "image_free",
        Reaches::ThreadLocal,
        Home::Owner,
        "removes from IMAGES",
    ),
    (
        "image_alive",
        Reaches::ThreadLocal,
        Home::Owner,
        "reads IMAGES; on a worker every handle would answer 0",
    ),
    // The framebuffer, FB - same family by name, different table.
    (
        "load_image",
        Reaches::ThreadLocal,
        Home::Owner,
        "REPLACES the FB framebuffer thread_local",
    ),
    // Process-global mixer only.
    (
        "audio_volume",
        Reaches::MixerOnly,
        Home::Owner,
        "aurora_audio::set_volume touches only the global MIXER; owner because the Home doc counts the mixer as frontend state",
    ),
    (
        "audio_stop",
        Reaches::MixerOnly,
        Home::Owner,
        "aurora_audio::stop_all touches only the global MIXER",
    ),
    (
        "music_volume",
        Reaches::MixerOnly,
        Home::Shared,
        "aurora_audio::set_loop_gain touches only the global MIXER, and never starts a stream",
    ),
    (
        "ambience_volume",
        Reaches::MixerOnly,
        Home::Shared,
        "aurora_audio::set_loop_gain touches only the global MIXER",
    ),
    (
        "ambience_stop",
        Reaches::MixerOnly,
        Home::Shared,
        "aurora_audio::stop_loop touches only the global MIXER",
    ),
];

/// The families this pin covers, by name. A row whose name matches one of these
/// and is absent from `HOME_REASONS` fails the test - which is the half that
/// stops the next row from joining the silent set unexamined.
const PINNED_FAMILIES: &[&str] = &[
    "image_",
    "load_image",
    "sound_",
    "load_sound",
    "play_sound",
    "play_wav",
    "play_music",
    "music_",
    "play_ambience",
    "ambience_",
    "audio_",
];

fn in_a_pinned_family(name: &str) -> bool {
    PINNED_FAMILIES.iter().any(|p| name.starts_with(p))
}

#[test]
fn a_row_reaching_a_thread_local_is_owner_and_says_why() {
    for (name, reaches, want, why) in HOME_REASONS {
        let b = lookup(name).unwrap_or_else(|| panic!("HOME_REASONS names no builtin: {name}"));
        assert!(
            !why.trim().is_empty(),
            "`{name}` is pinned with no reason, which is the same as not pinning it"
        );
        // The data itself cannot lie: a thread_local row written down as shared
        // is red here even before its row is looked at.
        if *reaches == Reaches::ThreadLocal {
            assert_eq!(
                *want,
                Home::Owner,
                "`{name}` reaches a thread_local, so the only sound Home is `owner`"
            );
        }
        assert_eq!(
            b.home, *want,
            "`{name}` is declared `{:?}` but it {why}, so it must be `{want:?}`",
            b.home,
        );
    }
}

/// The half that keeps the pin honest as the table grows.
#[test]
fn every_row_in_a_pinned_family_is_classified() {
    let pinned: HashSet<&str> = HOME_REASONS.iter().map(|(n, ..)| *n).collect();
    let unclassified: Vec<&str> = TABLE
        .iter()
        .filter(|b| in_a_pinned_family(b.name))
        .map(|b| b.name)
        .filter(|n| !pinned.contains(n))
        .collect();
    assert!(
        unclassified.is_empty(),
        "{} audio/image row(s) have no entry in HOME_REASONS: {unclassified:?}\n\
         Say which state each one reaches and therefore which Home it must have. \
         Four rows sat in the shared set because nobody had to answer that.",
        unclassified.len()
    );
}

/// And the control: the pin must actually be reaching rows. A family list that
/// matched nothing, or a `HOME_REASONS` that had quietly emptied, would leave
/// both tests above passing by not looking.
#[test]
fn the_home_pin_covers_a_real_and_mixed_set() {
    let covered = TABLE.iter().filter(|b| in_a_pinned_family(b.name)).count();
    assert!(
        covered >= 30,
        "the pinned families match only {covered} rows; the prefix list has drifted off the table"
    );
    assert!(
        HOME_REASONS.iter().any(|(.., h, _)| *h == Home::Shared),
        "every pinned row is `owner`, so the test would pass with `is_owner_only` returning true \
         for everything - it must contain at least one row that is deliberately shared"
    );
}

/// The suite is invoked ONE way, and the way is a name.
///
/// **The defect this prevents.** The profile the regression suite runs under was
/// spelled out as a literal flag pair in seven places - this repo's README,
/// CONTRIBUTING, `docs/PRIMITIVES.md`, `.claude-rules.md`, the CI workflow, a
/// comment in the root manifest, and the game repo's gate - and nothing made
/// them agree. They did not. The game's gate defaulted its own knob to empty,
/// which is cargo's dev profile, and ran the engine suite in DEBUG for months
/// while `CONTRIBUTING.md` said in as many words "not debug either". Every test
/// binary links the whole runtime, so the debug artifact tree reached 61 GB on a
/// 348 GB filesystem, which then hit 100% full with one megabyte unallocated.
/// The visible symptom was the desktop stalling on I/O.
///
/// So the profile is a cargo alias now - `cargo gate` - and this test is what
/// makes that a property rather than a promise. A file that spells the flags out
/// again is a second definition, free to drift exactly as the last seven did.
///
/// The needle is assembled at run time from pieces, so this file cannot match
/// itself and no exclusion has to be remembered.
#[test]
fn the_suite_command_is_written_down_once() {
    use std::path::{Path, PathBuf};

    // crates/aurora-abi -> crates -> <root>
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();

    // The one file allowed to define it, relative to the root.
    let home = "/.cargo/config.toml";
    // Assembled, never written: "--profile" + ' ' + "release-test".
    let needle = format!("--{} {}-{}", "profile", "release", "test");

    // TRACKED files, asked of git, rather than a directory walk. The scope of
    // this rule is "what this repository contains", and a walk answers a
    // different question: it also reads `.fleet/`, which is gitignored scratch
    // holding the append-only journals of past agent runs. Those journals QUOTE
    // the old command because that is what was true when they were written, and
    // editing them to satisfy a ratchet would be falsifying a record.
    //
    // If git cannot answer, this FAILS. A file-hygiene rule that quietly scans
    // nothing when the tooling is missing is the "passes by not looking" defect,
    // and it is the one this repo has been bitten by most.
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(&root)
        .args(["ls-files", "-z"])
        .output()
        .expect("`git ls-files` could not run - this rule cannot verify anything without it");
    assert!(
        out.status.success(),
        "`git ls-files` failed in {}: {}",
        root.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let files: Vec<PathBuf> = String::from_utf8_lossy(&out.stdout)
        .split('\0')
        .filter(|s| !s.is_empty())
        .filter(|s| {
            Path::new(s).extension().is_some_and(|x| {
                matches!(
                    x.to_string_lossy().as_ref(),
                    "md" | "rs" | "sh" | "ps1" | "yml" | "yaml" | "toml"
                )
            })
        })
        .map(|s| root.join(s))
        .collect();
    assert!(
        files.len() > 20,
        "git listed only {} candidate files - the rule is not reaching the tree, so \
         it would pass by looking at nothing",
        files.len()
    );

    let mut offenders = Vec::new();
    for f in &files {
        let rel = f
            .strip_prefix(&root)
            .map(|r| format!("/{}", r.display()))
            .unwrap_or_else(|_| f.display().to_string());
        if rel.replace('\\', "/") == home {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(f) else {
            continue;
        };
        for (i, line) in src.lines().enumerate() {
            if line.contains(&needle) {
                offenders.push(format!("{}:{}", rel.trim_start_matches('/'), i + 1));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "{} place(s) spell the suite's profile out instead of using the `cargo gate` \
         alias in .cargo/config.toml: {:?}\n\
         That is a second definition of how the suite runs, and the last time there \
         were several they disagreed - the game's gate ran the whole engine suite in \
         debug for months. Use `cargo gate` (or `cargo t -p <crate>` for one crate).",
        offenders.len(),
        offenders
    );
}

/// Every name [`clock_of`] and [`frequency_sensitive`] classify must be a real
/// row in the table.
///
/// The failure this exists to make impossible: a classification keyed by name
/// that quietly stops matching anything. Rename `frame_dt` in the table and the
/// clock check would go on compiling, answer "no frame-only builtin here" for
/// every program, and read as the code being clean - which is exactly how
/// `aurora-codegen`'s second list of builtin names failed, and why there is only
/// one table.
#[test]
fn clock_names_are_real_builtins() {
    let classified = [
        "frame_dt",
        "tick_alpha",
        "tick_count",
        "in_fixed_step",
        "now_ms",
        "music_now",
        "rand",
        "sleep_ms",
        "play_sound_at",
        "play_sound_handle",
        "play_sound_handle_at",
        "play_music",
    ];
    let missing: Vec<&str> = classified
        .iter()
        .copied()
        .filter(|n| !is_builtin(n))
        .collect();
    assert!(
        missing.is_empty(),
        "clock_of/frequency_sensitive classify {missing:?}, which are not builtins - \
         the classification has drifted off the table and now answers `Any` for them"
    );
    // And the classification must actually SAY something about them, or the
    // list above is decoration.
    for n in ["frame_dt", "tick_alpha"] {
        assert_eq!(clock_of(n), Clock::Frame, "{n}");
    }
    for n in ["tick_count", "in_fixed_step", "now_ms", "music_now"] {
        assert_eq!(clock_of(n), Clock::Reads, "{n}");
    }
    // The name this test caught on its FIRST real run: `now` is not a builtin
    // and never was - it came from a grep that matched a substring of the file
    // rather than a row of the table, and `clock_of` was quietly classifying a
    // name nothing could ever call.
    assert!(!is_builtin("now"), "`now` is not a builtin - `now_ms` is");
    // MEASURED AGAINST THE RUNTIME, and the reason this assertion is here: both
    // return a configured constant (`FIXED.step` and `1.0 / step`), so they are
    // the same answer from any caller. Calling them tick-only would refuse
    // correct code, and this is the line that says so out loud.
    for n in ["tick_delta", "tick_rate"] {
        assert_eq!(clock_of(n), Clock::Any, "{n}");
    }
    assert!(frequency_sensitive("rand").is_some());
    assert!(frequency_sensitive("tick_count").is_none());
}
