#!/usr/bin/env bash
# One screen: what every agent is doing RIGHT NOW, and what is wrong.
#
# The workflow's per-agent transcripts are written LIVE - measured, not assumed:
# a running agent's .jsonl grows continuously and its mtime is current. So there
# is no need to wait for an agent to finish to see what it is doing, and no need
# for agents to report progress into a file of their own.
#
# READ-ONLY BY CONSTRUCTION. In particular it never runs cargo: `cargo check`
# would take the target-directory lock and block every agent that is trying to
# build, so a monitor that used it would slow down the thing it is monitoring.
#
#   watch.sh [workflow-dir]     defaults to the newest workflow run
set -uo pipefail
ROOT="${FLEET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
WF="${1:-$(ls -dt "$HOME"/.claude/projects/*/*/subagents/workflows/wf_* 2>/dev/null | head -1)}"
F="$ROOT/.fleet"
now=$(date +%s)

echo "=== FLEET  $(date +%H:%M:%S) ==="
[ -d "$WF" ] && echo "run: $(basename "$WF")"

if [ -f "$WF/journal.jsonl" ]; then
  s=$(grep -c '"type":"started"' "$WF/journal.jsonl" 2>/dev/null || echo 0)
  r=$(grep -c '"type":"result"'  "$WF/journal.jsonl" 2>/dev/null || echo 0)
  echo "agents: $s spawned, $r finished, $((s-r)) running"
fi

echo
echo "--- WHAT EACH RUNNING AGENT IS DOING (live transcript) ---"
for f in $(ls -t "$WF"/agent-*.jsonl 2>/dev/null); do
  id=$(basename "$f" .jsonl); id=${id#agent-}
  age=$(( now - $(stat -c%Y "$f") ))
  # An agent silent for a long time is either thinking hard or wedged; either way
  # it is the thing worth looking at, so the age is always shown.
  line=$(tail -40 "$f" 2>/dev/null | python3 -c "
import sys,json
last=''
for l in sys.stdin:
    try: d=json.loads(l)
    except Exception: continue
    c=d.get('message',{}).get('content')
    if isinstance(c,list):
        for b in c:
            if b.get('type')=='tool_use':
                inp=str(b.get('input',{}))
                last=f\"{b.get('name')}: {inp[:88]}\"
            elif b.get('type')=='text' and b.get('text','').strip():
                last='says: '+b['text'].strip().replace(chr(10),' ')[:88]
print(last)
" 2>/dev/null)
  printf '  %s  %4ds  %s\n' "$id" "$age" "${line:-(nothing yet)}"
done
[ -n "$(ls "$WF"/agent-*.jsonl 2>/dev/null)" ] || echo "  (no transcripts yet)"

echo
echo "--- BOARD ---"
n_plan=$(ls "$F/plans" 2>/dev/null | wc -l)
n_jrnl=$(ls "$F/journals" 2>/dev/null | wc -l)
n_offer=$([ -f "$F/offers/index.tsv" ] && wc -l < "$F/offers/index.tsv" || echo 0)
echo "  plans: $n_plan   journals: $n_jrnl   offers: $n_offer   assignments: $([ -f "$F/assignments.md" ] && echo yes || echo no)"
for j in "$F"/journals/*.md; do
  [ -f "$j" ] || continue
  a=$(basename "$j" .md)
  last=$(grep -v '^##' "$j" | grep -v '^\s*$' | tail -1 | cut -c1-84)
  printf '  %-22s %s\n' "$a" "$last"
done

echo
echo "--- LOCKS ---"
"$ROOT/tools/fleet/lock.sh" status 2>/dev/null | sed 's/^/  /'

echo
echo "--- ANOMALIES ---"
bad=0
# A lock held far longer than any single edit should take. Not fatal - acquire
# reaps a silent holder - but it is the shape of a wedged agent.
for d in "$F"/locks/*/; do
  [ -f "$d/owner" ] || continue
  t=$(sed -n 2p "$d/owner"); held=$((now - t))
  if [ "$held" -gt 900 ]; then
    echo "  STALE LOCK  $(sed -n 3p "$d/owner") held ${held}s by $(sed -n 1p "$d/owner")"; bad=1
  fi
done
# An edit nobody held the lock for: the one case the fleet cannot otherwise see.
if [ -f "$F/baseline.sha" ]; then
  # `guard.sh check` EXITS 2 when it finds violations, and `set -o pipefail` makes the
  # whole pipeline inherit that 2 - so `... && bad=1` never ran and the monitor printed
  # UNLOCKED EDIT lines and then "none" in the same breath, which is worse than either
  # alone: a contradiction reads as noise and gets skimmed past. The flag must depend on
  # the OUTPUT, not on the exit status of the very command whose failure is the finding.
  unlocked=$("$ROOT/tools/fleet/guard.sh" check 2>/dev/null | grep '^UNLOCKED EDIT')
  if [ -n "$unlocked" ]; then printf '%s\n' "$unlocked" | sed 's/^/  /'; bad=1; fi
fi
# The tree must still parse. Cheap, and does NOT take the cargo lock.
broken=$(cd "$ROOT" && git diff --name-only 2>/dev/null | grep '\.rs$' | head -40 \
         | xargs -r -I{} sh -c 'rustc --edition 2021 --emit=metadata -o /dev/null {} 2>/dev/null || echo {}' 2>/dev/null | wc -l)
[ "${broken:-0}" -gt 0 ] && echo "  (note: $broken changed .rs files do not parse standalone - normal for crate members, not proof of breakage)"
git -C "$ROOT" status --short 2>/dev/null | head -1 >/dev/null
[ "$bad" = 0 ] && echo "  none"

echo
echo "--- TREE ---"
echo "  changed: $(git -C "$ROOT" status --short 2>/dev/null | wc -l) files    HEAD: $(git -C "$ROOT" log --oneline -1 2>/dev/null | cut -c1-60)"
