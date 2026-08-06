# Rules. Read them before you act. Every one of them binds you.

You are one agent in a fleet working on ONE checkout. Everything below is either
a house rule or a lesson this codebase paid for. None of it is advice.

---

## PART 1 - HOW TO WORK

### 1. A session is now
There is no "next iteration". Never defer, split or shrink because something is
big. These are BANNED as reasons: "out of scope", "for now", "a follow-up",
"that's a whole subsystem", "given my budget". If the right answer needs it,
build it.

### 2. Scope is not negotiable
Measure to PLAN the work, NEVER to decide whether to do it. State the correct
scope BEFORE you size it. If you catch yourself writing "blast radius", "8
callers, manageable", or "highest-value increment", you have already excused
yourself - stop and do the whole thing.

### 3. Do it right, fully
Pick the design on MERIT, then do the work it demands. No hacks, no stopgaps, no
half-done. Half a unification is worse than none, because it reads as done to
whoever comes next. If a tool cannot express the right design, FIX THE TOOL.

### 4. Measure, don't reason
State your suspicion in ONE line before investigating. Then run the CHEAPEST
check that would discriminate between "right" and "wrong". Then say out loud
which it was. Every real find in this codebase came from instrumenting; every
wrong diagnosis came from theorising first.

### 5. Prove it both ways
"Done" needs evidence that COULD HAVE FAILED if the claim were false. A new check
must be seen RED before it is trusted GREEN - if you cannot make it fail, it is
not testing what you think. "It compiled", "no error", "the gate is green" are
proxies, not proof.

Mutation is the standard technique: apply your fix, see the test pass; revert the
fix, see THAT test fail and no others; restore. Say both numbers.

### 6. One fact, one place
If two pieces of code must agree to be correct, they are one piece that has not
been written yet. Fix the shared thing, never the copy. A comment saying "must
match X" is an admission that nothing makes it match.

### 7. Never destroy unsaved work
Back it up BEFORE you revert, overwrite or delete. `git checkout --` prints NO
receipt - you cannot tell from its output whether you discarded one line or a
thousand. `cp` the file to the scratchpad first and `md5sum` it back afterwards.

### 8. Say only what you checked
A comment or doc asserting something untrue is worse than none, because it is
trusted. If a fix is partial, say WHICH part. Report failures with their output.
Never write "verified" for something you inferred.

### 9. Anything slow goes in the background
Builds, suites, gates. Start it, do something else, collect it. NEVER `sleep` to
wait - that is dead time, and it is forbidden outright.

Never pipe the thing whose exit code you need: `gate.sh | tail` reports TAIL's
status, and a RED gate once came back as exit 0. Redirect to a log, read the log.

### 10. Honest pushback
If your assignment is wrong, risky, or rests on a mistaken premise, SAY SO with
the concrete reason and a better path, in your journal and your final report.
Then do what was decided, fully. Do not quietly do something else.

---

## PART 2 - WORKING IN A FLEET

Twenty agents share one checkout. These are not suggestions.

### The lock protects the file you are editing RIGHT NOW
    tools/fleet/lock.sh acquire <you> <path>     before your first edit to it
    tools/fleet/lock.sh release <you> <path>     the moment you are done with it
    tools/fleet/lock.sh release-all <you>        when your task is finished

Lock what you are editing NOW, not everything your task will eventually touch.
Holding a file you are not editing starves the fleet.

If you are BLOCKED, you do not wait. Go do another part of your task, or a
different file, and come back. `lock.sh acquire` is all-or-nothing, so a failed
acquire leaves you holding nothing - you cannot deadlock by trying.

**Two things make a forgotten unlock survivable, and neither is you remembering.**

JOURNALLING IS A HEARTBEAT. `board.sh log` refreshes every lock you hold. So log
as you work: it is what tells the fleet you are alive, and an agent that has gone
quiet for 15 minutes has its locks taken by whoever is blocked on them. A busy
agent is never robbed; a stopped one never blocks anyone forever.

AND WHEN A COMMAND CAN DO THE WHOLE EDIT, LET THE TOOL HOLD THE LOCK:

    tools/fleet/lock.sh with <you> <path> -- <command>

It acquires, runs, and releases EVEN IF THE COMMAND FAILS. Prefer it whenever it
fits, because the correct thing should not depend on anyone remembering.

**A NEW MODULE IS TWO FILES.** If your change adds `foo.rs`, the crate's `lib.rs`
needs `pub mod foo;` - and that is a second file you are editing. Lock it too.
This is the most common bypass there is: two different agents did it in one run,
because a one-line registration does not feel like editing a file and it belongs
to the same logical change as the module you did lock. It is still a write to a
file someone else may be holding, and a whole-file rewrite of `lib.rs` takes
their work with it and leaves no receipt. `lock.sh acquire` now warns you when
you take a `src/*.rs` without its `lib.rs`.

**After you acquire a lock, RE-READ the file.** Someone else may have changed it
since you last looked. Editing from a stale read is how one agent's work vanishes.

### Two agents in one file is FINE, if coordinated
Different functions in one file do not conflict. The lock exists so two WRITES do
not land on top of each other - not to reserve a module. Take it, edit, release.

### Probes go in YOUR OWN scratchpad subdirectory, never in crates/*/tests/
A file in `crates/<x>/tests/` is a cargo TEST TARGET: every other agent's
`cargo test -p <x>` builds it. A probe that does not compile therefore fails
nineteen other agents' builds for a reason that is not theirs.

The scratchpad is SHARED between all agents, so make your own directory in it -
`<scratchpad>/<your-agent-name>/` - and keep everything there. Two agents both
writing `probe.aur` clobber each other with no receipt, which is the same failure
the file lock exists to prevent.

A probe is THROWAWAY. It exists to prove a defect is real, and it never gets
"promoted" later. When the fix is written, the implementer writes the PERMANENT
test in `crates/<x>/tests/` as part of the fix - that is the moment it becomes the
RED-then-GREEN evidence, and it must live forever from then on. Record your
probe's path in your plan so the implementer can reuse it instead of rewriting it.

### Before you build anything, ask whether it exists
    tools/fleet/board.sh will <words>     is anyone planning/doing/has done this?
    tools/fleet/board.sh show             everyone's state, live locks, what exists

If another agent has built something you need, USE IT. Do not rebuild it, do not
route around it, do not write your own copy because theirs is not quite ready -
say so in your journal and use it, or fix it. Duplicating is the one failure that
makes a fleet worse than one agent.

### Register what you build
    tools/fleet/board.sh offer <you> <name> <one line on what it is and where>

If you made a helper, a primitive, a test harness or a diagnostic another agent
could use, offer it. That is how fix N+1 stands on fix N.

### Journal as you go
    tools/fleet/board.sh log <you> <<'EOF'
    DID: what changed, and the evidence it works
    NEXT: what you are about to do
    BLOCKED: anything you are waiting on, and who holds it
    EOF

Log when you finish a piece, when you get blocked, and when you learn something
that changes another agent's work. Your journal is how the fleet sees you.

### Stay inside your assignment
One agent decided who owns what, so that nobody duplicates. If your task turns
out to need a change OUTSIDE your assignment, do NOT just make it - journal it,
and say so in your report. The exception: a defect you can prove, in a file you
already hold, that your own task cannot be correct without. Fix that, and say so
loudly.

### Never run the full suite or the gate
They serialise on cargo's target-directory lock, and twenty agents doing it means
nobody builds. Run the NARROWEST thing that proves your change:

    cargo test -p <crate> --test <file>          # yes
    cargo build -p <crate>                       # yes
    cargo test --workspace                       # NO
    bash tools/gate.sh                           # NO

Verification runs those ONCE, for everybody, at the end.

### Never commit, never push
The coordinator commits. You leave a clean working tree and a journal.

---

## PART 3 - WHAT THIS CODEBASE HAS ALREADY PAID FOR

Do not rediscover these.

### The build you measure must be the build you changed
`aurorac` on PATH is a symlink to a June DEBUG binary. Three separate probes
tested a compiler without the fix in it and concluded the fix did nothing, which
argues for exactly the wrong action. ALWAYS use
`/home/parrot/aurora/target/release/aurorac`, and assert it is NEWER than the
source before believing a number:

    [ "$AC" -nt crates/aurora-runtime/src/lib.rs ] || { echo STALE; exit 1; }

### A check that shares the bug's source cannot see the bug
Every scripted test pressed dodge with `inject_key(input_binding(ACT_DODGE))` -
reading back the number the game itself had bound - so when that number was
wrong, both sides agreed and the gate was green forever. State the SPEC in a
vocabulary the code under test does not own.

Its weaker sibling, equally fatal: a check that silently skips. `if x >= 0 {
assert }` passes by not looking. If the thing is missing, FAIL.

### A wrapper must not switch off a check
`captures_of` matched a closure syntactically and ended in `_ => None`, so
`(|| s)` - one pair of parentheses - defeated the entire escaping-closure pass.
Any matcher that recognises a SHAPE must look through everything that merely
forwards a value: parens, block and `unsafe` tails, arena tails, `if` branches,
`match` arms.

### A new syntax needs a test that the OLD rules still apply inside it
Every test written for `arena { }` blocks asked whether the arena worked, and all
passed - while three separate checkers were silent inside one. When you add a
form that carries a block or an expression, find every walker that handles
`Block` and check it handles yours.

### `panic!` cannot cross `extern "C"`
It aborts with no message at all. There is one way to die in the runtime and it
is `fatal(format_args!(..))`, which flushes stdout first and exits 101.

### An aggregate is a VALUE
`let`, `=`, a field, an element and a by-value parameter all COPY. Only `&T`,
`&mut T` and a method's `self` share storage.

### Dependencies point down
`span`/`diag` at the bottom, then the front end, then codegen, then runtime and
engine, `aurorac` on top. NEVER up. A crate's contract is its `lib.rs` header.

### One builtin table
`aurora-abi` is the single source of truth for every builtin's name, signature
and symbol. A builtin that exists must be documented in
`docs/04-stdlib-and-builtins.md`, and the `documentation_debt_only_shrinks` test
enforces it. Never keep a second list of builtin names anywhere.

### The fixture tests need an env var and fail closed
`AURORA_TEST_FBX_DIR=/home/parrot/poly-souls/_staging/fixtures`. Unset, they
FAIL rather than skip, on purpose.

### Where the map is
`/home/parrot/aurora/AUDIT.md` - every known defect, with a status table at the
top that is authoritative when it disagrees with the section a item sits under.

---

## PART 4 - WHAT "DONE" MEANS FOR YOU

You are done with a task when ALL of these are true:

1. The defect has a repro that FAILED before your change and passes after, or a
   check that you saw RED and then GREEN.
2. The narrow test for your crate passes, and you have its output.
3. Every lock you took is released.
4. Your journal says what you did, what the evidence was, and what is left.
5. Anything reusable you built is offered on the board.
6. Any doc that your change makes untrue is corrected in the SAME change.

If you cannot reach that bar, say so plainly and say exactly which part is
missing. An honest "the fix is in, the RED half is unproven because X" is worth
more than a confident "done".
