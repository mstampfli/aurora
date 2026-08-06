export const meta = {
  name: 'aurora-fleet',
  description: 'Plan, assign, implement and verify Aurora fixes across a coordinated fleet',
  whenToUse: 'A broad correctness sweep of the Aurora compiler+runtime with many agents on one checkout',
  phases: [
    { title: 'Survey', detail: 'each agent surveys one area and proposes what to fix, and which files' },
    { title: 'Assign', detail: 'ONE agent decides who owns what, so nothing is duplicated' },
    { title: 'Implement', detail: 'agents fix their assignment, locking files they are editing now' },
    { title: 'Verify', detail: 'independent agents try to REFUTE each claim' },
    { title: 'Resolve', detail: 'find edits that bypassed the lock, and recover anything lost' },
  ],
}

const ROOT = '/home/parrot/aurora'
const RULES = `${ROOT}/tools/fleet/FLEET_RULES.md`
// Idle this long with no journal entry and another agent may reap your locks.
const STALE = 900

// Every agent is handed the same rules, the same tools, and the same standard of
// evidence. The differences between agents are the AREA and nothing else.
const COMMON = `
You are an agent in a fleet working on ONE checkout at ${ROOT}.

FIRST, BEFORE ANYTHING ELSE: read ${RULES} in full and obey every line of it.
It is not background - it is the standard you are held to, and it contains
lessons this codebase already paid for in silent corruption. Read it now.

Then read ${ROOT}/AUDIT.md - the status table at the top is authoritative.

Coordination tools (all relative to ${ROOT}):
  tools/fleet/board.sh will <words>          is anyone planning/doing/has done this?
  tools/fleet/board.sh show                  every agent's state, live locks, what exists
  tools/fleet/board.sh mytask <you>          your assignment, verbatim
  tools/fleet/board.sh log <you> <<'EOF' ... EOF     journal - DID / NEXT / BLOCKED
  tools/fleet/board.sh offer <you> <name> <what>     register something reusable
  tools/fleet/lock.sh acquire <you> <path>   before your FIRST edit to that file
  tools/fleet/lock.sh release <you> <path>   the moment you are done with it
  tools/fleet/lock.sh with <you> <path> -- <cmd>   acquires, runs, ALWAYS releases

IF YOUR CONTEXT IS COMPACTED - and on a task this long it may be - you lose your
own history, never the work. Everything you need is on disk BY DESIGN, but only
if you go and get it. Before you edit anything else:
  cat ${RULES}                              the rules, in full - re-read them
  tools/fleet/board.sh mytask <you>         your assignment, authoritative
  tools/fleet/board.sh mine <you>           your journal: what you already did
  tools/fleet/lock.sh status | grep <you>   the files you STILL HOLD
  git diff --stat                           what has already changed in the tree
Two things you must never assume. That you hold no locks - a forgotten lock
stalls every agent waiting on that file until it is reaped out from under work
that may be half-finished. And that work you cannot remember did not happen -
check the diff before redoing it, and your journal before dropping it.

This is the real reason you journal continuously: your journal is written for the
version of you that has forgotten this turn.

HARD CONSTRAINTS, no exceptions:
- Lock a file before editing it; RE-READ it after acquiring, because someone may
  have changed it since you looked. Release as soon as you are done with THAT
  file - not at the end of your task. Where one command does the whole edit, use
  'lock.sh with', which releases even if the command fails.
- JOURNAL AS YOU WORK: 'board.sh log' is also your heartbeat. Locks held by an
  agent that has been silent for ${STALE}s are reaped by whoever is blocked on
  them, so an agent that works quietly can have a file taken mid-task. Log when
  you finish a piece, when you get blocked, and when you learn something.
- If acquire says BLOCKED, do NOT wait. Work on another file or another part of
  your task and come back. A failed acquire leaves you holding nothing.
- NEVER run 'cargo test --workspace' or 'tools/gate.sh'. They serialise the whole
  fleet on cargo's target lock. Run only 'cargo test -p <crate> --test <file>' or
  'cargo build -p <crate>'.
- CARGO TAKES AN EXCLUSIVE LOCK ON target/. If a build prints "Blocking waiting
  for file lock", that is another agent building, not a hang - it will proceed.
  So BATCH your work: make several edits, then build ONCE. A build per edit
  multiplies the queue by twenty and the fleet grinds.
- IF YOUR BUILD FAILS, FIRST ASK WHOSE FAULT IT IS:
      cd ${ROOT} && tools/fleet/guard.sh health
  It says whether the tree compiles at all. Nineteen agents "fixing" an error
  somebody else introduced is worse than the error. If the tree is broken and it
  is not your file, journal it and work on something else.
- LEAVE EVERY FILE COMPILING when you release its lock. A half-finished edit in a
  released file blocks everyone.
- NEVER git commit, git push, git checkout, git stash or git reset. The
  coordinator commits. Leave the tree clean and your journal complete.
- Before building anything, run 'board.sh will <topic>'. If another agent has it,
  USE it or coordinate - never duplicate, never route around.
- If you measure anything with the compiler, use ${ROOT}/target/release/aurorac
  and first assert it is NEWER than the source. The binary on PATH is a stale
  June debug build and has already caused three wrong conclusions.
`

const AREAS = [
  ['handles-typed',    'AUDIT 6: handles are untyped i64 in the SURFACE language. The Rust side has typed keys (Body2, Body3, ItemId, Key<JNode>) but everything flattens to i64 across the ABI, so image_width(a physics body) compiles and answers -1. Design and build distinct handle types with no arithmetic and no int cast.', 'audit 6\\b'],
  ['handles-lifecycle','AUDIT 5: image and sound handles are raw Vec indices. A freed image answers -1 silently where an entity ABORTS with a diagnostic; sounds have no deallocator at all so they leak. Make a stale image handle loud, give sounds a release, using the aurora_slot::SlotMap that already exists.', 'audit 5\\b'],
  ['exhaustive-match', 'AUDIT 13: EnumDecl exists, typeck infers arm types, and NOTHING errors on a missing variant. "A match that forgets Ready does not compile" is false today and the poly-souls phase model depends on it. Build exhaustiveness checking.', 'audit 13\\b'],
  ['slices',           'AUDIT 27 step 1: [T] parses and typechecks as a distinct type that nothing can be converted INTO, so it is unusable. Make an array coerce to a slice at parameters, lets and returns; a slice is a two-slot [ptr,len] value like str already is. Bounds-check indexing against the runtime length.', 'audit 27\\b'],
  ['batch-image',      'AUDIT 16: image_pixel(img,x,y) is one host call per pixel; a 1280x720 scan is 921,600 calls, ~19ms. Design named batch reductions (see how image_mean_luma and image_diff already do it) and keep the sampling set IDENTICAL so existing thresholds stay valid.', 'audit 16\\b'],
  ['batch-joints',     'AUDIT 17: r3d_clip_joint_world / r3d_joint_world are one call per joint per axis; pose.aur sweeps 80 joints x 3 axes x 2 clips. 13 and 7 call sites. Build the batch form.', 'audit 17\\b'],
  ['batch-f32',        'AUDIT 18: f32_load/f32_store are one call per float and the netcode blobs are read and written one at a time. Build a bulk form on top of the blob handles that already exist.', 'audit 18\\b'],
  ['unsafe-audit',     'AUDIT 11: the unsafe extern "C" surface is unaudited. Host functions take raw pointers from codegen and nothing systematically checks them. Go through every one, and for each say what it assumes and whether anything enforces it. Fix what you can prove wrong.', 'audit 11\\b'],
  ['sanitizer',        'AUDIT 12: nothing has ever run under a sanitiser. A nightly toolchain IS installed. Run the runtime and codegen tests under -Zsanitizer=address (use --target x86_64-unknown-linux-gnu, and ASAN_OPTIONS=detect_leaks=0 for the first pass). Report and fix what it finds. Do not run the whole workspace.', 'audit 12\\b'],
  ['backend-agreement','The interpreter and codegen have disagreed three times, and only the interpreter was right (!T filtering, attach, ?&T). Build a systematic comparison: for every language construct, does the interpreter agree with the JIT? Every disagreement is a defect in one of them.', '^backend agreement'],
  ['walker-completeness','A new AST form silently skips every walker that ends in a catch-all: arena blocks were invisible to region checking, escape checking and move checking at once. Enumerate every ExprKind and every walker in check/typeck/ast/codegen, and find which variants each one drops. That table is the deliverable; fix what it exposes.', '^walker completeness'],
  ['refs-to-locals',   'AUDIT 9: three attempts to break a returned &T to a local failed, using the method that reliably corrupts a closure. That is absence of evidence, not evidence of absence. Settle it: either produce the repro or produce the argument for why it cannot happen, and encode whichever in a test.', 'audit 9\\b'],
  ['debug-release',    'AUDIT 21: there is no debug/release distinction, so "checked continuously in debug builds" has nothing to hang on and co-requirement checks must happen at spawn. Build the distinction.', 'audit 21\\b'],
  ['typeck-holes',     'Audit aurora-typeck for what it accepts that it should not. Numeric inference, generic instantiation, method resolution, field access on the wrong type. Write programs that SHOULD be errors, find which are silently accepted, fix them.', '^aurora-typeck'],
  ['parser-recovery',  'Audit aurora-parser: malformed input that produces a wrong tree rather than a diagnostic, error recovery that swallows the next item, spans that point at the wrong place. A parser that mis-parses silently is worse than one that refuses.', '^aurora-parser'],
  ['netcode',          'Audit crates/aurora-runtime/src/netgame.rs for correctness: what a hostile or lossy peer can do, what happens on reconnect, whether the reconcile can be made to disagree. Its tests are strong on the happy path - attack the rest.', '^netcode'],
  ['render3d',         'Audit aurora-render3d and aurora-window for silent-wrong-answer defects: handles that answer -1, state that leaks between frames, anything that returns a plausible number when it should refuse.', '^(aurora-)?render3d'],
  ['ecs-semantics',    'Attack the ECS from the language side: nested queries, queries in systems vs plain functions, attach/detach during iteration, world_clear in odd places, the parallel scheduler. The query cache and liveness bytes are NEW - try hard to break them.', '^ecs\\b|^attack the ecs'],
  ['docs-vs-reality',  'Every claim in README.md and docs/*.md is either true of the code or a defect. Check them mechanically. A doc that lies is worse than no doc because it is trusted. Report each falsehood and fix the doc or the code, whichever is wrong.', '^docs\\b|^every claim'],
  ['stdlib',           'Audit crates/aurora-std: every function for edge cases (0, empty, negative, max, NaN), and whether any of it duplicates something the runtime already does better. modp exists because two poly-souls modules had each written it.', '^stdlib\\b|^aurora-std'],
]

// A FRESH RUN STARTS CLEAN. A lock left over from a previous run would block an
// agent today for something that finished yesterday, and a stale plan would be
// read as somebody's live intent.
await agent(`Run exactly these, in ${ROOT}, and report what they printed:

  # NEVER blindly wipe .fleet: a resumed or re-launched run would destroy the
  # surveys of the run it is continuing. Refuse if plans already exist and say so.
  if [ -n "$(ls ${ROOT}/.fleet/plans 2>/dev/null)" ]; then
    echo "REFUSING to reset: $(ls ${ROOT}/.fleet/plans | wc -l) plans already exist."
    echo "This is a CONTINUATION, not a fresh run. Leave them alone."
  else
    rm -rf ${ROOT}/.fleet
  fi
  cd ${ROOT} && tools/fleet/guard.sh baseline
  cd ${ROOT} && git status --short | head -20

The baseline is the hash of every tracked file, so an edit made WITHOUT taking a
lock can be detected afterwards. Report the git status output verbatim: the fleet
should start from a clean tree, and if it is not clean the coordinator needs to
know before twenty agents start editing.`,
  { label: 'reset', phase: 'Survey' })

// ---------------------------------------------------------------- phase 1
phase('Survey')
log(`surveying ${AREAS.length} areas in parallel`)

const PLAN_SCHEMA = {
  type: 'object',
  required: ['area', 'findings', 'files', 'proposal'],
  properties: {
    area: { type: 'string' },
    findings: {
      type: 'array',
      description: 'Concrete defects found, each with the evidence that it is real',
      items: {
        type: 'object',
        required: ['what', 'evidence', 'severity'],
        properties: {
          what: { type: 'string' },
          evidence: { type: 'string', description: 'what you ran or read that shows it' },
          severity: { type: 'string', enum: ['silent-corruption', 'crash', 'wrong-answer', 'perf', 'docs'] },
        },
      },
    },
    files: { type: 'array', items: { type: 'string' }, description: 'files you would need to edit' },
    proposal: { type: 'string', description: 'what you would do, concretely' },
    dependsOn: { type: 'array', items: { type: 'string' }, description: 'other areas whose work you need first' },
  },
}

// A RUN THAT ALREADY HAS SURVEYS DOES NOT SURVEY AGAIN.
//
// The workflow engine's own result cache is SESSION-scoped: fork the session and
// `resumeFromRunId` matches the run but finds no cache, so twenty finished
// surveys silently re-run. Measured, the hard way. Plans on disk do not care
// which session wrote them, so that is where resumability actually lives.
const existing = await agent(`List the surveys already on disk. Run:

  ls -1 ${ROOT}/.fleet/plans/*.json 2>/dev/null

For each file, report its PATH, its "area" field, and as "findingCount" how
many entries its "findings" array has. Use jq or python - do NOT print the file
contents. The count is deliberately NOT called "findings": that key means the
ARRAY everywhere else, and a number wearing its name crashed the run summary.

Return a MANIFEST only. The files stay on disk and the assigner reads them
itself: copying 200KB of survey text through an agent's output costs minutes of
generation and buys nothing, which is exactly what the first version of this did.

If the directory is empty or missing, return an empty list.`,
  { label: 'list-existing-surveys', phase: 'Survey', schema: {
      type: 'object',
      required: ['surveys'],
      properties: { surveys: { type: 'array', items: {
        type: 'object',
        required: ['path', 'area'],
        properties: {
          path: { type: 'string' },
          area: { type: 'string' },
          findingCount: { type: 'number' },
        },
      } } },
  } })

const recovered = existing?.surveys ?? []
if (recovered.length) {
  log(`${recovered.length} surveys on disk (${recovered.reduce((n, s) => n + (s.findingCount || 0), 0)} findings) - skipping the survey phase`)
}

const plans = recovered.length ? recovered : await parallel(AREAS.map(([name, brief]) => () =>
  agent(`${COMMON}

You are agent "${name}". This is the SURVEY phase: you find out what is broken
and propose what to do. You do NOT fix anything yet and you edit NO source file.

YOUR AREA:
${brief}

Do this:
1. Read the rules file and AUDIT.md.
2. Run 'tools/fleet/board.sh will <a few words about your area>' to see whether
   anyone else is already on it.
3. INVESTIGATE by measuring, not by reading alone. Write probe programs, run
   narrow tests, compile small examples. A defect you can demonstrate is worth
   ten you suspect.
4. Post your plan:
   cd ${ROOT} && tools/fleet/board.sh plan ${name} <<'EOF'
   <one line of intent, then the files you need, then the detail>
   EOF
5. Return the structured result.

Be specific about FILES - the assigner uses them to keep agents apart. Be honest
in 'findings': a finding with no evidence is noise that will cost another agent
an hour.`,
    { label: `survey:${name}`, phase: 'Survey', schema: PLAN_SCHEMA })
))

const good = plans.filter(Boolean)   // late surveys are appended after UNSURVEYED runs
log(`${good.length}/${AREAS.length} surveys returned; ${good.reduce((n, p) => n + (p.findings?.length || 0), 0)} findings`)

// Areas with no survey behind them: the ones whose surveys were lost when a run
// was interrupted, plus any that never ran. Named explicitly, because an
// assigner that only sees plans will silently omit whatever has none - and
// "nobody looked at it" is not the same as "there is nothing there".
const SURVEYED_KEYS = recovered.map(s => (s.area || '').toLowerCase().trim())
// Matched by an EXPLICIT per-area pattern, never by guessing from the name.
// Guessing failed in both directions: 'typeck-holes' never matched the survey
// titled 'aurora-typeck: ...', and 'sanitizer' appears inside audit 11's text,
// so a substring test called an unsurveyed area surveyed.
const UNSURVEYED = AREAS.filter(([, , pat]) =>
  !SURVEYED_KEYS.some(a => new RegExp(pat, 'i').test(a)))
// SURVEY THE MISSING ONES. Handing an unsurveyed area to the assigner as
// "investigate it yourself" makes it strictly worse input than the fifteen that
// DO have a survey - the assigner would be choosing between concrete findings
// and a vague brief, and the vague one loses every time. So they get the same
// treatment the others got, and the assigner sees twenty comparable surveys.
let filled = []
if (UNSURVEYED.length) {
  log(`${UNSURVEYED.length} areas have NO survey - surveying them now: ${UNSURVEYED.map(a => a[0]).join(', ')}`)
  filled = (await parallel(UNSURVEYED.map(([name, brief]) => () =>
    agent(`${COMMON}

You are agent "${name}". This is the SURVEY phase: you find out what is broken
and propose what to do. You do NOT fix anything and you edit NO source file.

YOUR AREA:
${brief}

Do this:
1. Read the rules file and AUDIT.md.
2. Run 'tools/fleet/board.sh will <a few words about your area>' to see whether
   anyone else is already on it.
3. INVESTIGATE by measuring, not by reading alone. Write probe programs, run
   narrow tests, compile small examples - in YOUR OWN scratchpad subdirectory,
   never in crates/*/tests/. A defect you can demonstrate is worth ten you
   suspect.
4. Post your plan:
   cd ${ROOT} && tools/fleet/board.sh plan ${name} <<'EOF'
   <one line of intent, then the files you need, then the detail>
   EOF
5. ALSO write it where the assigner reads from, so it survives anything:
   cd ${ROOT} && cat > .fleet/plans/${name}.json <<'EOF'
   <the same structured result, as JSON>
   EOF
6. Return the structured result.

Be specific about FILES - the assigner uses them to keep agents apart. A finding
with no evidence is noise that will cost another agent an hour.`,
      { label: `survey:${name}`, phase: 'Survey', schema: PLAN_SCHEMA })
  ))).filter(Boolean)
  log(`${filled.length}/${UNSURVEYED.length} late surveys returned`)
}

// ---------------------------------------------------------------- phase 2
phase('Assign')

const ASSIGN_SCHEMA = {
  type: 'object',
  required: ['assignments', 'rationale'],
  properties: {
    assignments: {
      type: 'array',
      items: {
        type: 'object',
        required: ['agent', 'owns', 'files'],
        properties: {
          agent: { type: 'string' },
          owns: { type: 'string' },
          files: { type: 'array', items: { type: 'string' } },
          mustWaitFor: { type: 'array', items: { type: 'string' } },
          mustUse: { type: 'string', description: "what another agent is building that this one must use rather than rebuild" },
        },
      },
    },
    rationale: { type: 'string', description: 'overlaps found and how they were resolved' },
    dropped: { type: 'array', items: { type: 'string' }, description: 'proposals deliberately NOT assigned, and why' },
  },
}

const assignment = await agent(`${COMMON}

You are the ASSIGNER, and you are the only one. Every other agent has surveyed an
area and posted a plan. Your job is to decide WHO DOES WHAT so that nothing is
duplicated, nothing is dropped silently, and agents do not fight.

Here is the MANIFEST of completed surveys. READ EACH FILE YOURSELF - they are on
disk, and they hold the findings you are assigning:

${JSON.stringify(good, null, 1)}

  cd ${ROOT} && cat .fleet/plans/<file>     for each one

AND HERE ARE THE SURVEYS THAT RAN JUST NOW, for the areas whose earlier surveys
were lost. Treat them exactly like the rest - they are not second-class for
having arrived late:

${JSON.stringify(filled, null, 1)}

AND SPLIT ANYTHING THAT WOULD HOLD THE CRITICAL PATH. Measured on the first real
run: 17.2 agent-hours finished in 3.0 wall-clock hours, but ONE owner
(netgame.rs, a 2400-line rewrite) ran 113 of those 181 minutes alone. Nothing
else mattered to the wall clock - the other twenty-odd agents were done and
waiting. So an area big enough to dominate must be divided into parts that can
run at the same time, even where one owner would have been tidier: two owners at
40 minutes beat one at 113, and the coordination cost is paid in tokens rather
than in time. Look for the biggest single body of work FIRST and ask whether it
splits; if it genuinely cannot, say so in 'dropped' so the next run knows why.

CONSOLIDATE HARD OTHERWISE. Twenty surveyors found the work; FIVE TO TEN agents
will do it, and no more than ten. That is deliberate: an owner who holds a coherent area
carries its context, sees how its pieces interact, and reuses its own fixes -
where twenty owners each holding one finding spend most of their effort
coordinating, contend for the same files, and duplicate the shared parts.

So group related findings under ONE owner. Several findings in one crate, or one
subsystem, or one class of defect, belong to a single agent. An area with two
findings and an area with eight can be the same owner if they touch the same
code.

Decide, and be decisive:
1. ONE owner per piece of work. Where two agents proposed the same thing, pick
   one and tell the other what to do instead - do not split it.
2. Where one agent's work depends on another's, say so in mustWaitFor, and tell
   the dependent what to USE rather than rebuild (mustUse).
3. Keep agents apart in FILES where you can. Where they must share a file, say so
   explicitly so they expect the lock and coordinate rather than being surprised.
   crates/aurora-runtime/src/lib.rs is ~7000 lines and many tasks touch it: keep
   the number of agents in it small and tell them who else is in there.
4. Anything you deliberately do NOT assign goes in 'dropped' WITH THE REASON.
   Silently dropping work is the one thing you must not do.
5. Order matters: put work that unblocks others first.
6. NOTHING IS DROPPED FOR BEING TOO SMALL. Fewer owners means each owner does
   more, not that findings are discarded. A finding that no owner takes must
   appear in 'dropped' with a reason that is about the FINDING - "not real",
   "already fixed", "wrong" - never about capacity.

Then write it to the board, using EXACTLY this shape, one block per agent, with
the agent's name in the heading so 'board.sh mytask' can find it:

cd ${ROOT} && tools/fleet/board.sh assign <<'EOF'
## <agent-name>
OWNS: <what, concretely>
FILES: <the files this agent may edit>
WAIT FOR: <agents, or "nobody">
USE: <what another agent is building that you must not rebuild, or "nothing">
## <next agent>
...
EOF

Return the structured result too.`,
  { label: 'assign', phase: 'Assign', schema: ASSIGN_SCHEMA })

log(`assigned ${assignment?.assignments?.length ?? 0} agents; dropped ${assignment?.dropped?.length ?? 0} proposals`)

// ---------------------------------------------------------------- phase 3
phase('Implement')

const DONE_SCHEMA = {
  type: 'object',
  required: ['agent', 'changed', 'evidence', 'complete'],
  properties: {
    agent: { type: 'string' },
    changed: { type: 'array', items: { type: 'string' }, description: 'files actually edited' },
    evidence: { type: 'string', description: 'the RED-then-GREEN, with both numbers' },
    complete: { type: 'boolean', description: 'false if any part is unfinished - say which in remaining' },
    remaining: { type: 'string' },
    offered: { type: 'array', items: { type: 'string' }, description: 'reusable things registered on the board' },
    concerns: { type: 'string', description: 'anything the assignment got wrong, or that another agent should know' },
  },
}

const MAX_WORKERS = 10
const assigned = (assignment?.assignments ?? []).map(a => a.agent)
const names = assigned.length ? assigned : AREAS.map(([n]) => n)

// A cap in code as well as in the prompt: an assigner that ignored the
// instruction would otherwise put twenty agents back into one checkout, which is
// the thing this run exists to stop.
//
// BUT THE CAP MUST NOT BE ENFORCED BY TRUNCATION. slice() alone would leave
// owners 11..N named in assignments.md, with real findings under them, and no
// agent ever spawned to do the work - findings that LOOK owned and are silently
// never implemented. That is exactly the failure the assigner itself is
// forbidden from committing, arriving through the back door in the runner. So
// the surplus is REDISTRIBUTED: every owner past the cap is folded into a kept
// owner, which then reads both assignment blocks. The cap holds AND nothing is
// dropped, which truncation cannot give you.
const workers = names.slice(0, MAX_WORKERS).map(name => ({ name, alsoOwns: [] }))
names.slice(MAX_WORKERS).forEach((extra, i) => workers[i % workers.length].alsoOwns.push(extra))
if (names.length > MAX_WORKERS) {
  log(`assigner returned ${names.length} owners; folded ${names.length - MAX_WORKERS} into the first ${MAX_WORKERS} - none dropped`)
}
// There is no floor. A genuinely coherent three-owner split is a valid answer,
// and inventing owners to hit a number would split coherent work across agents
// for the sake of a count. But too few owners also means no parallelism and one
// agent carrying twenty areas, so it is surfaced rather than passed over.
if (workers.length < 5) {
  log(`WARNING: only ${workers.length} owners for ${AREAS.length} surveyed areas - check .fleet/assignments.md for work consolidated past the point of usefulness`)
}
log(`implementing with ${workers.length} agents: ${workers.map(w => w.name + (w.alsoOwns.length ? ` (+${w.alsoOwns.join(', ')})` : '')).join(', ')}`)

const DONE_FIELDS = `Return the structured result. 'complete: false' with an honest 'remaining' is
worth far more than a confident 'true' - the verify phase will find out either
way, and a false claim wastes another agent's time.`

const VERDICT_SCHEMA = {
  type: 'object',
  properties: {
    agent: { type: 'string' },
    stands: { type: 'boolean', description: 'false if the claim does not survive scrutiny' },
    why: { type: 'string', description: 'what you ran, and what it showed' },
    // REQUIRED, and it is the anti-rubber-stamp. "Looks right" cannot be written
    // here: the field demands the command that was run, the failure it produced
    // with the fix removed, and the md5 that proves the file was put back. A
    // verifier that did not actually do it has to say so.
    mutation: {
      type: 'string',
      description: 'the mutation you ran: what you reverted, the exact test output WITHOUT the fix, and the md5sum proving you restored the file. If you did not run one, say why not - do not describe one you did not run.',
    },
    regressions: { type: 'string', description: 'anything this change broke elsewhere' },
  },
  required: ['agent', 'stands', 'why', 'mutation'],
}

// PIPELINED, not two barriers. An agent's work is verified the moment that agent
// finishes, rather than after the slowest of twenty - so a refutation comes back
// while there is still time to act on it, and the wall clock is the longest
// single chain instead of the sum of two slowest-of-twenty.
phase('Verify')
const pairs = await pipeline(
  workers,

  // --- implement
  w => agent(`${COMMON}

You are agent "${w.name}". This is the IMPLEMENT phase.

START by reading your assignment - it is authoritative, and it may differ from
what you proposed:

  cd ${ROOT} && tools/fleet/board.sh mytask ${w.name}
  cd ${ROOT} && tools/fleet/board.sh show
${w.alsoOwns.length ? `
YOU ALSO OWN THE WORK ASSIGNED TO ${w.alsoOwns.map(n => `"${n}"`).join(' and ')}.
The assigner named more owners than this run spawns, so those blocks were folded
into yours instead of being dropped. They are yours now and nobody else is coming
for them - read them and do them to the same standard as your own:

${w.alsoOwns.map(n => `  cd ${ROOT} && tools/fleet/board.sh mytask ${n}`).join('\n')}
` : ''}
Then do the work, to the standard in the rules file:
- lock each file before its first edit, RE-READ it, edit, release when done
- if BLOCKED, do something else and come back - never wait
- prove every fix BOTH WAYS: the check RED before it is GREEN, by mutation
- run only narrow tests (cargo test -p <crate> --test <file>)
- journal as you go (it is also your heartbeat), and offer anything reusable
- if you need something another agent is building, USE it; if it is not ready,
  say so in your journal and coordinate - do not build a second one

When you are done, release every lock you still hold:
  cd ${ROOT} && tools/fleet/lock.sh release-all ${w.name}

${DONE_FIELDS}`,
    { label: `fix:${w.name}`, phase: 'Implement', schema: DONE_SCHEMA }),

  // --- verify, as soon as THAT agent is done
  (d, w) => {
    if (!d) return null
    return agent(`${COMMON}

You are a VERIFIER. You did not write this change and you are not here to agree
with it. Your job is to REFUTE the claim below, and to default to "does not
stand" when you cannot confirm it.

CLAIM by agent "${w.name}":
  changed:   ${JSON.stringify(d.changed)}
  evidence:  ${d.evidence}
  complete:  ${d.complete}
  remaining: ${d.remaining ?? '(none stated)'}

Do this:
1. Read the actual diff of those files (git diff -- <files>).
2. Check the claimed evidence EXISTS and actually discriminates. A test that
   passes without the fix proves nothing - revert the fix, see whether the test
   really fails, then restore it and verify with md5sum that you did.
3. Look for the failure modes the rules file names: a check that shares the bug's
   source, a check that silently skips, a wrapper that switches the check off, a
   new form that every walker drops, a doc left saying the old thing.
4. Run the narrow tests for the affected crate yourself.
5. NEVER run the full suite or the gate, and NEVER commit.

Return 'stands: false' if the claim is overstated in ANY part, and say exactly
which part. Being wrong in the agent's favour is the expensive mistake here.`,
      { label: `verify:${w.name}`, phase: 'Verify', schema: VERDICT_SCHEMA })
      .then(v => ({ done: d, verdict: v }))
  },
)

// ---------------------------------------------------------------- collisions
// The lock is advisory, so ask whether anyone bypassed it. Every acquire left a
// snapshot, so a clobbered edit is recoverable rather than gone - but somebody
// has to look, and this is where.
phase('Resolve')
const collisions = await agent(`${COMMON}

You are the RESOLVER. The lock is advisory: an agent that edited a file without
taking its lock could have overwritten another agent's uncommitted work, and a
whole-file write leaves no receipt.

Run:

  cd ${ROOT} && tools/fleet/guard.sh check

It lists every tracked file that changed since the fleet started, and says
whether a lock was held while it changed. "UNLOCKED EDIT" is the case that
matters.

For each UNLOCKED EDIT:
1. Find out who did it - 'tools/fleet/board.sh will <filename>' and the journals
   under .fleet/journals/ will usually say.
2. Decide whether anything was LOST. Every acquire took a snapshot of the whole
   tree:
      tools/fleet/guard.sh list
      git show <ref>:<path>
   Compare the current file against the snapshots taken around the time the other
   agent was working on it. If an edit vanished, restore it - and say exactly
   what you restored and from which snapshot.
3. If two agents' changes to one file both survive but CONTRADICT each other
   (two fixes for the same thing, or one routing around the other), reconcile
   them into the single correct version. Prefer the one that matches the rules:
   fix the shared thing, not the copy.

If 'guard.sh check' reports no unlocked edits, say so plainly and stop - do not
invent work.

Report: which files were edited unlocked, whether anything was lost, what you
restored, and what you reconciled.`,
  { label: 'resolve-collisions', phase: 'Resolve' })

const settled = pairs.filter(Boolean)
const done = settled.map(p => p.done).filter(Boolean)
const v = settled.map(p => p.verdict).filter(Boolean)
const held = v.filter(x => x.stands)
log(`${done.length} implemented; ${held.length} stand, ${v.length - held.length} refuted`)

// WHO IS MISSING, SAID OUT LOUD. `pairs.filter(Boolean)` drops any owner whose agent
// DIED - agent() returns null on a terminal API error after retries - and the counts
// above then describe only the survivors. That is a silent gap wearing the shape of a
// result. Two owners were lost exactly this way on the first real run, when a
// suspended machine closed their connections mid-response, and the loss was found
// only by reconstructing the roster by hand afterwards.
//
// Matching is LOOSE because a verdict's `agent` field is filled by the verifier and
// one of them wrote its own name ("verify-backends") rather than the claim owner's.
const returned = new Set(done.map(d => d.agent))
const lost = workers.map(w => w.name).filter(n => !returned.has(n))
const unverified = done
  .map(d => d.agent)
  .filter(n => !v.some(x => String(x.agent || '').includes(String(n))))
if (lost.length) {
  log(`!! ${lost.length} OWNER(S) RETURNED NOTHING: ${lost.join(', ')}`)
  log(`!! their work is unstarted, half-done or unproven, and it is now the coordinator's`)
}
if (unverified.length) {
  log(`!! ${unverified.length} IMPLEMENTED BUT NEVER VERIFIED: ${unverified.join(', ')}`)
}

return {
  surveyed: good.length,
  // Array.isArray, not `?? []`: a RECOVERED survey carries only a manifest entry,
  // and an earlier version of it put a COUNT under this same key - so this line
  // called .map on a number and killed the whole run in its final phase, after
  // every agent had already finished. The findings themselves are on disk.
  findings: good.flatMap(p =>
    (Array.isArray(p.findings) ? p.findings : []).map(f => `[${f.severity}] ${p.area}: ${f.what}`)),
  assignment,
  implemented: done,
  verdicts: v,
  refuted: v.filter(x => !x.stands),
  // Both are usually empty. When they are not, they are the most important thing
  // the run produced: work nobody did, and claims nobody attacked.
  lost,
  unverified,
  collisions,
}
