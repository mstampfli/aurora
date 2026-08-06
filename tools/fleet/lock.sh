#!/usr/bin/env bash
# File mutex for a fleet of agents editing one workspace.
#
# WHY A LOCK AND NOT "JUST BE CAREFUL": two agents editing one file is not a
# merge conflict, it is one agent's edit silently vanishing under the other's
# whole-file write. There is no receipt for that, which is the same failure mode
# as `git checkout --`.
#
# ATOMICITY comes from `mkdir`, which POSIX guarantees fails if the directory
# exists. No flock, no lockfile race, no dependency.
#
# DEADLOCK is prevented by acquiring a set in SORTED order, all-or-nothing: an
# agent that cannot get every path it asked for releases what it got and is told
# who holds the rest, so it can go do something else. A partial hold is exactly
# how two agents wait on each other forever.
#
#   lock.sh acquire <agent> <path>...   0 = got them all, 1 = got none
#   lock.sh release <agent> <path>...
#   lock.sh release-all <agent>
#   lock.sh owner <path>
#   lock.sh status
#   lock.sh reap <seconds>              free locks held longer than this
set -uo pipefail

ROOT="${FLEET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOCKS="$ROOT/.fleet/locks"
mkdir -p "$LOCKS"

# A path becomes one flat directory name, so nested paths cannot collide with
# each other's parents.
key() { printf '%s' "$1" | tr '/' '%'; }

cmd="${1:-status}"

case "$cmd" in
  acquire)
    agent="${2:?agent name}"; shift 2
    # Sorted, so every agent requests overlapping sets in the same order.
    mapfile -t paths < <(printf '%s\n' "$@" | sort -u)
    got=()
    for p in "${paths[@]}"; do
      d="$LOCKS/$(key "$p")"
      if mkdir "$d" 2>/dev/null; then
        printf '%s\n%s\n%s\n' "$agent" "$(date +%s)" "$p" > "$d/owner"
        got+=("$p")
      else
        holder=$(head -1 "$d/owner" 2>/dev/null || echo "?")
        held=$(( $(date +%s) - $(sed -n 2p "$d/owner" 2>/dev/null || date +%s) ))
        # SELF-HEALING, at the one moment it matters. An agent that stops without
        # releasing would otherwise stall the fleet forever, and a watchdog that
        # polls for that is a whole extra moving part. Instead the agent that is
        # actually blocked reaps the stale lock and takes it.
        #
        # Stale means "held this long with no heartbeat", and journalling
        # heartbeats - so a busy agent is never robbed, and a dead one never
        # blocks anyone past the limit.
        if [ "$held" -gt "${FLEET_STALE:-900}" ]; then
          echo "REAPED $p from $holder (idle ${held}s)"
          rm -rf "$d"
          if mkdir "$d" 2>/dev/null; then
            printf '%s\n%s\n%s\n' "$agent" "$(date +%s)" "$p" > "$d/owner"
            got+=("$p"); continue
          fi
        fi
        # All-or-nothing: give back everything taken so far.
        for g in "${got[@]:-}"; do [ -n "$g" ] && rm -rf "$LOCKS/$(key "$g")"; done
        echo "BLOCKED $p held by $holder (${held}s) - do something else and come back"
        exit 1
      fi
    done
    # THE AUDIT TRAIL. A lock answers "who holds this NOW", which is the wrong
    # question after the fact: an agent that acquires, edits and correctly
    # RELEASES leaves a changed file held by nobody - indistinguishable from an
    # agent that never locked it at all. So every acquire is also recorded, and
    # `guard.sh check` asks the log "was this ever held?" instead of asking the
    # lock "is it held now?".
    for p in "${paths[@]}"; do
      h=$(sha256sum "$ROOT/$p" 2>/dev/null | cut -d' ' -f1)
      printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$agent" "$p" ACQUIRE "${h:-none}" >> "$ROOT/.fleet/lockaudit.tsv"
    done
    # A RECOVERY POINT AT EVERY ACQUIRE. Measured at ~36ms, and it makes the
    # difference between "another agent clobbered my work" and "another agent
    # clobbered my work, and here it is". The lock is advisory; this is what
    # makes ignoring it survivable rather than silent.
    "$(dirname "${BASH_SOURCE[0]}")/guard.sh" snap "acquire-$agent" >/dev/null 2>&1 || true
    echo "ACQUIRED ${paths[*]}"
    # THE MOST COMMON BYPASS - twice in one run, by two different agents. An agent
    # creates a new module, locks the new FILE, and then adds `pub mod x;` to the
    # crate's lib.rs, which it never locked: a one-line registration does not feel
    # like "editing a file", and it is part of the same logical change as the module
    # that WAS locked. It is still an edit to a file others are writing, and a
    # whole-file rewrite of lib.rs takes their work with it and leaves no receipt.
    # Warn exactly where it is relevant - a src/ file that is not lib.rs, acquired
    # without its crate's lib.rs - so it lands at the moment the mistake is made
    # rather than in a rules file read an hour ago.
    for p in "${paths[@]}"; do
      case "$p" in
        crates/*/src/*.rs)
          [ "$(basename "$p")" = "lib.rs" ] && continue
          libp="${p%%/src/*}/src/lib.rs"
          printf '%s\n' "${paths[@]}" | grep -qxF "$libp" && continue
          [ -f "$ROOT/$libp" ] || continue
          echo "note: if this adds a NEW module, $libp is a second file you are editing - lock it too"
          ;;
      esac
    done
    ;;

  with)
    # RAII. Acquire, run, ALWAYS release - even when the command fails, and even
    # when the agent would have forgotten. An agent that holds a file it is not
    # editing starves the whole fleet, so the fleet must not depend on anyone
    # remembering.
    #
    #   lock.sh with <agent> <path>... -- <command>...
    agent="${2:?agent name}"; shift 2
    paths=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do paths+=("$1"); shift; done
    [ "${1:-}" = "--" ] && shift
    if ! "$0" acquire "$agent" "${paths[@]}"; then exit 1; fi
    trap '"$0" release "$agent" "${paths[@]}" >/dev/null 2>&1' EXIT INT TERM
    "$@"; rc=$?
    trap - EXIT INT TERM
    "$0" release "$agent" "${paths[@]}" >/dev/null
    exit $rc
    ;;

  heartbeat)
    # "I am still alive and still working." Refreshes the timestamp on every lock
    # this agent holds, so `reap` frees the locks of agents that have STOPPED
    # without ever touching the locks of one that is busy.
    agent="${2:?agent name}"; n=0
    for d in "$LOCKS"/*/; do
      [ -f "$d/owner" ] || continue
      if [ "$(sed -n 1p "$d/owner")" = "$agent" ]; then
        p=$(sed -n 3p "$d/owner")
        printf '%s\n%s\n%s\n' "$agent" "$(date +%s)" "$p" > "$d/owner"
        n=$((n+1))
      fi
    done
    echo "heartbeat $agent ($n locks)"
    ;;

  release)
    agent="${2:?agent name}"; shift 2
    for p in "$@"; do
      d="$LOCKS/$(key "$p")"
      holder=$(head -1 "$d/owner" 2>/dev/null || echo "")
      if [ -z "$holder" ]; then
        echo "NOTHELD $p"
      elif [ "$holder" != "$agent" ]; then
        # Releasing another agent's lock would hand it a file being edited under
        # it. Refuse loudly rather than "fix" the fleet by force.
        echo "REFUSED $p is held by $holder, not $agent"; exit 1
      else
        rm -rf "$d"; echo "RELEASED $p"
        h=$(sha256sum "$ROOT/$p" 2>/dev/null | cut -d' ' -f1)
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$agent" "$p" RELEASE "${h:-none}" >> "$ROOT/.fleet/lockaudit.tsv"
      fi
    done
    ;;

  release-all)
    agent="${2:?agent name}"
    n=0
    for d in "$LOCKS"/*/; do
      [ -d "$d" ] || continue
      if [ "$(head -1 "$d/owner" 2>/dev/null)" = "$agent" ]; then
        p=$(sed -n 3p "$d/owner"); h=$(sha256sum "$ROOT/$p" 2>/dev/null | cut -d' ' -f1)
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$agent" "$p" RELEASE "${h:-none}" >> "$ROOT/.fleet/lockaudit.tsv"
        rm -rf "$d"; n=$((n+1))
      fi
    done
    echo "RELEASED $n locks held by $agent"
    ;;

  owner)
    d="$LOCKS/$(key "${2:?path}")"
    [ -f "$d/owner" ] && head -1 "$d/owner" || echo "FREE"
    ;;

  status)
    now=$(date +%s); any=0
    for d in "$LOCKS"/*/; do
      [ -f "$d/owner" ] || continue
      any=1
      a=$(sed -n 1p "$d/owner"); t=$(sed -n 2p "$d/owner"); p=$(sed -n 3p "$d/owner")
      echo "$p  <-  $a  ($((now - t))s)"
    done
    [ "$any" = 0 ] && echo "(no locks held)"
    ;;

  reap)
    # A dead agent must not stall the fleet forever. Only ever run by the
    # coordinator, never by a working agent.
    max="${2:-1800}"; now=$(date +%s); n=0
    for d in "$LOCKS"/*/; do
      [ -f "$d/owner" ] || continue
      t=$(sed -n 2p "$d/owner")
      if [ $((now - t)) -gt "$max" ]; then
        echo "REAPED $(sed -n 3p "$d/owner") from $(sed -n 1p "$d/owner") after $((now - t))s"
        p=$(sed -n 3p "$d/owner"); h=$(sha256sum "$ROOT/$p" 2>/dev/null | cut -d' ' -f1)
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$(sed -n 1p "$d/owner")" "$p" RELEASE "${h:-none}" >> "$ROOT/.fleet/lockaudit.tsv"
        rm -rf "$d"; n=$((n+1))
      fi
    done
    echo "reaped $n"
    ;;

  *) echo "usage: lock.sh {acquire|release|release-all|owner|status|reap}"; exit 2 ;;
esac
