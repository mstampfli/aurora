#!/usr/bin/env bash
# The fleet's shared memory: plans, one assignment per agent, journals, offers.
#
# WHY: twenty agents that cannot see each other will each build the same helper,
# or worse, each route around a defect another one is fixing. Every question an
# agent needs answered before it decides anything - "is someone already doing
# this?", "what am I supposed to be doing?", "what already exists that I should
# use?" - costs one command here.
#
#   board.sh plan   <agent>  <<'EOF' ... EOF   declare intent + files, once
#   board.sh assign          <<'EOF' ... EOF   THE ASSIGNER ONLY: who does what
#   board.sh mytask <agent>                    your assignment, verbatim
#   board.sh will   <words>                    is anyone planning/doing/has done this?
#   board.sh log    <agent>  <<'EOF' ... EOF   append to your journal
#   board.sh offer  <agent> <name> <what>      register something REUSABLE you made
#   board.sh show                              everyone's state, locks, offers
#   board.sh mine   <agent>                    your own journal
set -uo pipefail

ROOT="${FLEET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
F="$ROOT/.fleet"
mkdir -p "$F/plans" "$F/journals" "$F/offers"

cmd="${1:-show}"
case "$cmd" in
  plan)  a="${2:?agent}"; cat > "$F/plans/$a.md";   echo "planned: $a" ;;

  assign)
    # ONE agent writes this, after every plan is in. Two agents deciding who owns
    # what is how both of them decide they own it.
    cat > "$F/assignments.md"; echo "assignments recorded"
    ;;

  mytask)
    a="${2:?agent}"
    if [ ! -f "$F/assignments.md" ]; then echo "(no assignments yet)"; exit 0; fi
    # The block from this agent's heading to the next one.
    awk -v me="$a" '
      /^##[ \t]+/ { on = ($0 ~ me) }
      on { print }
    ' "$F/assignments.md"
    # Re-reading the assignment is the first thing an agent does after losing its
    # context, so it is where the rest of the recovery route belongs. Everything an
    # agent needs is on disk BY DESIGN - but only if it knows to go and get it.
    cat <<RECOVER

--- lost your context? everything below is on disk, recover it before editing ---
  cat $ROOT/tools/fleet/FLEET_RULES.md     the rules, in full - re-read them
  tools/fleet/board.sh mine $a             your own journal: what you already did
  tools/fleet/lock.sh status | grep $a     the files you STILL HOLD right now
  tools/fleet/board.sh show                what every other agent is doing
  git diff --stat                          what has already changed in the tree
Assume nothing about your own earlier work: your journal and the diff are the
record, your memory of it is not.
RECOVER
    ;;

  will)
    # "Is anyone already planning, doing, or finished with this?" - the question
    # that stops a duplicate before it is written.
    q="${*:2}"; [ -n "$q" ] || { echo "usage: board.sh will <words>"; exit 2; }
    echo "=== ASSIGNED to someone ==="
    grep -in -- "$q" "$F/assignments.md" 2>/dev/null || echo "(nothing)"
    echo "=== PLANNED by someone ==="
    grep -rin -- "$q" "$F/plans" 2>/dev/null | sed 's|.*/plans/||' || echo "(nothing)"
    echo "=== ALREADY DONE (journals) ==="
    grep -rin -- "$q" "$F/journals" 2>/dev/null | sed 's|.*/journals/||' | tail -20 || echo "(nothing)"
    echo "=== ALREADY BUILT (use it, do not rebuild) ==="
    grep -in -- "$q" "$F/offers/index.tsv" 2>/dev/null || echo "(nothing)"
    ;;

  log)
    a="${2:?agent}"
    { echo "## $(date +%H:%M:%S)"; cat; echo; } >> "$F/journals/$a.md"
    # Journalling IS the heartbeat. An agent that is working says so here, which
    # keeps its locks alive; one that has stopped goes quiet and its locks become
    # reapable. That way the fleet never frees a file out from under someone busy
    # and never stalls forever on someone dead.
    "$ROOT/tools/fleet/lock.sh" heartbeat "$a" >/dev/null 2>&1 || true
    echo "logged: $a"
    # A COMPACTED AGENT DOES NOT KNOW WHAT IT HOLDS. Its context was summarised and
    # the acquire went with it, but the lock is still real and every agent waiting on
    # that file is still waiting - until it is reaped ${FLEET_STALE}s later, out from
    # under work that may still be half-finished. Journalling is the one thing every
    # agent does on every turn, so it is the only place a standing reminder lands
    # without depending on the agent remembering to look.
    held=$("$ROOT/tools/fleet/lock.sh" status 2>/dev/null | awk -v me="$a" '$3==me {print "  "$1}')
    if [ -n "$held" ]; then
      echo "you HOLD these files - release each the moment you are done with it:"
      printf '%s\n' "$held"
    fi
    ;;

  offer)
    # Something another agent should USE rather than rebuild. The whole point of
    # the fleet is that fix N+1 stands on fix N.
    a="${2:?agent}"; name="${3:?name}"; shift 3
    printf '%s\t%s\t%s\n' "$name" "$a" "$*" >> "$F/offers/index.tsv"
    echo "offered: $name"
    ;;

  show)
    echo "=== WHAT EVERY AGENT IS DOING ==="
    for p in "$F"/plans/*.md; do
      [ -f "$p" ] || continue
      a=$(basename "$p" .md)
      intent=$(grep -m1 -v '^\s*$' "$p" | cut -c1-100)
      last=$(tail -n 20 "$F/journals/$a.md" 2>/dev/null | grep -v '^##' | grep -v '^\s*$' | tail -1 | cut -c1-100)
      echo "- $a: $intent"
      [ -n "$last" ] && echo "    last: $last"
    done
    [ -n "$(ls -A "$F/plans" 2>/dev/null)" ] || echo "(nobody has planned yet)"
    echo
    echo "=== FILES BEING EDITED RIGHT NOW ==="
    "$ROOT/tools/fleet/lock.sh" status
    echo
    echo "=== BUILT AND REUSABLE - USE THESE, DO NOT REBUILD THEM ==="
    if [ -s "$F/offers/index.tsv" ]; then
      while IFS=$'\t' read -r name who what; do echo "- $name (by $who): $what"; done < "$F/offers/index.tsv"
    else
      echo "(nothing offered yet)"
    fi
    ;;

  mine) cat "$F/journals/${2:?agent}.md" 2>/dev/null || echo "(no journal yet)" ;;

  *) echo "usage: board.sh {plan|assign|mytask|will|log|offer|show|mine}"; exit 2 ;;
esac
