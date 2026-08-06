# fleet - many agents, one checkout, no lost work

Four phases. Twenty agents survey in parallel, ONE agent decides who owns what,
the owners implement, and independent agents try to refute what they claim.

    Survey  ->  Assign  ->  Implement  ->  Verify
    (20)        (1)         (20)           (per claim)

Run it:

    Workflow({ scriptPath: "/home/parrot/aurora/tools/fleet/fleet.js" })

Edit `fleet.js` to change the AREAS list - that is the work the fleet does.

## The four files

| file | what it is |
|---|---|
| `FLEET_RULES.md` | every rule an agent is held to, handed to all of them verbatim |
| `lock.sh` | the file mutex |
| `board.sh` | plans, assignments, journals, offers - the shared memory |
| `fleet.js` | the workflow: the phases, the agent prompts, the schemas |

Runtime state lives in `.fleet/` at the repo root and is gitignored. Delete it to
start a clean run.

## Why each piece is the way it is

**The lock covers what you are editing NOW, not what your task will touch.**
Reserving a whole task's file set up front serialises the fleet for no reason.
Acquire before the first edit to a file, release when done with that file.

**`acquire` is atomic and all-or-nothing.** Atomic because it is `mkdir`, which
POSIX guarantees fails if the directory exists. All-or-nothing, in sorted order,
because a partial hold is exactly how two agents wait on each other forever. A
blocked agent therefore holds nothing and simply goes and does something else.

**Two agents in one file is fine.** Different functions do not conflict. The lock
exists so one whole-file write does not land on another - and the protocol says
RE-READ after acquiring, because editing from a stale view is how an edit
silently vanishes.

**A forgotten unlock cannot stall the fleet.** Three mechanisms, none of which is
an agent remembering:

- `lock.sh with <agent> <path> -- <cmd>` releases even if the command fails.
- `board.sh log` heartbeats every lock the agent holds, so journalling is what
  proves it is alive.
- `acquire` reaps a lock whose owner has been silent past `FLEET_STALE` (900s)
  and takes it. The agent that is actually blocked does the reaping, at the one
  moment it matters - no watchdog, no polling. A busy agent is never robbed.

### It has already paid for itself once, against its own author

While smoke-testing `guard.sh`, I appended a newline to `AUDIT.md` to simulate an
unlocked edit and then cleaned up with `git checkout -- README.md AUDIT.md`. That
reverted the test newline AND 92 lines of real work in the same file - three
findings written up minutes earlier. `git checkout --` prints nothing, so there
was no receipt and no error; the loss was only noticed because `git status` had
one fewer file in it than expected.

The snapshot taken by `guard.sh snap` during that same smoke test still had them:

    git fsck --lost-found | awk '/dangling commit/{print $3}' \
      | xargs -I{} sh -c 'git show {}:AUDIT.md | grep -q "<something I wrote>" && echo {}'
    git show <commit>:AUDIT.md > recovered.md

All 92 lines came back. The mechanism is worth its 36ms because the failure it
covers leaves no trace at all - and because the person most sure they will not
need it is exactly the person who just did.

**One assigner.** Two agents deciding who owns what is how both decide they own
it. The assigner reads every plan, gives each piece exactly one owner, records
what each agent must WAIT FOR and must USE rather than rebuild, and must list
anything it deliberately drops with the reason. Silent dropping is the failure it
exists to prevent.

**`board.sh will <words>`** answers "is anyone planning, doing, or finished with
this?" across assignments, plans, journals and offers. It is the question that
stops a duplicate before it is written.

**Verifiers are told to refute** and default to "does not stand". They never
verify their own work.

## Two constraints that keep it fast

Agents never run `cargo test --workspace` or `tools/gate.sh`: they serialise on
cargo's target-directory lock, so twenty agents doing it means nobody builds.
They run `cargo test -p <crate> --test <file>`. The coordinator runs the suite
and the gate ONCE, after.

Agents never commit. The coordinator does, after the gate is green.

## Checking the fleet from outside

    tools/fleet/board.sh show          who is doing what, live locks, what exists
    tools/fleet/lock.sh status         just the locks, with how long each is held
    tools/fleet/board.sh mine <agent>  one agent's full journal
    tools/fleet/lock.sh reap 900       free locks idle longer than this
