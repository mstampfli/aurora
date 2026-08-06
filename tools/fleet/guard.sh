#!/usr/bin/env bash
# Safety net for edits that bypassed the lock.
#
# THE LOCK IS ADVISORY. An agent that simply edits a file will clobber another
# agent's uncommitted work, and a whole-file write leaves no receipt at all -
# the same reason `git checkout --` is dangerous. So two things:
#
#   RECOVERY  every acquire writes a snapshot of the whole worktree to a hidden
#             ref. Nothing is ever unrecoverable, even when the lock was ignored.
#   DETECTION `guard.sh check` reports any tracked file that changed while it was
#             held by nobody, or held by someone else. That is an unlocked edit,
#             and it is exactly the case the fleet cannot otherwise see.
#
#   guard.sh snap <label>     recovery point, without touching HEAD or the index
#   guard.sh baseline         record the hash of every tracked file
#   guard.sh check            what changed since baseline, and whether it was locked
#   guard.sh restore <ref>    put a snapshot's version of the tree somewhere safe
#   guard.sh list             the snapshots taken so far
set -uo pipefail

ROOT="${FLEET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 1
F="$ROOT/.fleet"
mkdir -p "$F"

case "${1:-check}" in
  snap)
    # A commit object holding the whole worktree, reachable from a ref nobody
    # looks at, WITHOUT staging anything: a temporary index means the agent's
    # real index and HEAD are untouched. Recovery costs nothing until it is
    # needed, and then it is `git show <ref>:<path>`.
    label="${2:-auto}"
    tmp=$(mktemp) || exit 1
    GIT_INDEX_FILE="$tmp" git read-tree HEAD 2>/dev/null
    GIT_INDEX_FILE="$tmp" git add -A 2>/dev/null
    tree=$(GIT_INDEX_FILE="$tmp" git write-tree 2>/dev/null)
    rm -f "$tmp"
    [ -n "$tree" ] || { echo "snap failed"; exit 1; }
    commit=$(git commit-tree "$tree" -p HEAD -m "fleet snapshot: $label" 2>/dev/null)
    [ -n "$commit" ] || { echo "snap failed"; exit 1; }
    ref="refs/fleet/snap/$(date +%s)-$label"
    git update-ref "$ref" "$commit"
    echo "$ref"
    ;;

  baseline)
    git ls-files -z | xargs -0 sha256sum 2>/dev/null > "$F/baseline.sha"
    echo "baseline: $(wc -l < "$F/baseline.sha") files"
    ;;

  check)
    [ -f "$F/baseline.sha" ] || { echo "no baseline - run 'guard.sh baseline' first"; exit 1; }
    git ls-files -z | xargs -0 sha256sum 2>/dev/null > "$F/now.sha"
    # Files whose content moved since the baseline.
    changed=$(diff <(sort "$F/baseline.sha") <(sort "$F/now.sha") 2>/dev/null \
              | grep '^>' | awk '{print $3}' | sort -u)
    [ -n "$changed" ] || { echo "no changes since baseline"; exit 0; }
    bad=0
    audit="$F/lockaudit.tsv"
    while read -r p; do
      [ -n "$p" ] || continue
      holder=$("$ROOT/tools/fleet/lock.sh" owner "$p" 2>/dev/null)
      if [ "$holder" != "FREE" ]; then
        echo "ok             $p   (held by $holder)"
        continue
      fi
      # NOT held right now - but "is it held now" is the wrong question after the
      # fact. An agent that acquires, edits and correctly RELEASES leaves exactly
      # the same evidence as one that never locked at all: a changed file held by
      # nobody. Reporting those as bypasses meant every well-behaved agent became
      # an alarm the moment it did the right thing, and real bypasses drowned in
      # them. Only the audit log can tell the two apart.
      was=$(awk -F'\t' -v q="$p" '$3==q {print $2}' "$audit" 2>/dev/null | sort -u | paste -sd, -)
      # "Was it ever locked" is NOT enough either - that clears an agent who
      # acquires, releases, and only THEN edits the file. Trading the false alarm
      # for a false clearance is the worse bug: a quiet detector is trusted.
      # So compare CONTENT against the hash stamped when the window closed. Equal
      # means every change happened inside a held window; different means the file
      # moved after the lock was gone, which is the real bypass.
      rel=$(awk -F'\t' -v q="$p" '$3==q && $4=="RELEASE" {h=$5} END{print h}' "$audit" 2>/dev/null)
      cur=$(sha256sum "$p" 2>/dev/null | cut -d' ' -f1)
      if [ -z "$was" ]; then
        echo "UNLOCKED EDIT  $p   (changed, and NOBODY has ever held its lock)"
        bad=1
      elif [ -z "$rel" ] || [ "$rel" = "none" ]; then
        echo "unattributable $p   (held by $was, but its window closed before hashes were recorded)"
      elif [ "$cur" = "$rel" ]; then
        echo "ok             $p   (held by $was, unchanged since release)"
      else
        echo "UNLOCKED EDIT  $p   (held by $was, but CHANGED AFTER the lock was released)"
        bad=1
      fi
    done <<< "$changed"
    # The log only knows what it was present for. Say so rather than let a gap
    # read as an accusation.
    if [ -f "$audit" ]; then
      first=$(head -1 "$audit" | cut -f1)
      [ -n "$first" ] && echo "(lock audit begins $(date -d "@$first" +%H:%M:%S); edits released before then cannot be attributed)"
    fi
    if [ "$bad" = 1 ]; then
      echo
      echo "An unlocked edit means two agents could have been writing that file."
      echo "Nothing is lost - every acquire snapshotted the tree:"
      echo "  tools/fleet/guard.sh list"
      echo "  git show <ref>:<path>   to read any earlier version"
      exit 2
    fi
    ;;

  restore)
    ref="${2:?a snapshot ref, see guard.sh list}"; path="${3:?a path}"
    out="$F/restored/$(date +%s)"
    mkdir -p "$(dirname "$out/$path")"
    git show "$ref:$path" > "$out/$path" 2>/dev/null \
      && echo "$out/$path" \
      || { echo "not in that snapshot"; exit 1; }
    ;;

  list)
    git for-each-ref --sort=-refname --format='%(refname)  %(subject)' refs/fleet/snap 2>/dev/null \
      | head -40
    [ -n "$(git for-each-ref refs/fleet/snap 2>/dev/null)" ] || echo "(no snapshots)"
    ;;

  health)
    # "Is the tree broken, and is it my fault?" Nineteen agents seeing a build
    # error somebody else caused will start fixing it, which is worse than the
    # error. One command answers it.
    #
    # CACHED FOR 60s, because this runs `cargo check`, which takes the very
    # target-directory lock agents are told not to contend on. Twenty agents
    # asking the same question would serialise twenty workspace checks - the
    # monitor becoming the congestion. A 60s-old answer to "is the tree broken"
    # is still the right answer almost always, and the cost of being wrong is one
    # extra look.
    if [ -f "$F/health.cache" ] && [ $(( $(date +%s) - $(stat -c%Y "$F/health.cache") )) -lt 60 ]; then
      cat "$F/health.cache"; exit "$(cat "$F/health.rc" 2>/dev/null || echo 0)"
    fi
    if cargo check --workspace --quiet 2>"$F/health.err"; then
      echo "TREE OK - if your build fails, it is your change" | tee "$F/health.cache"
      echo 0 > "$F/health.rc"
    else
      { echo "TREE BROKEN - somebody's edit does not compile. It may not be yours:"
        grep -m5 -E "^error" "$F/health.err" || true
        echo "(full output: .fleet/health.err)"; } | tee "$F/health.cache"
      echo 1 > "$F/health.rc"
      exit 1
    fi
    ;;

  *) echo "usage: guard.sh {snap|baseline|check|restore|list|health}"; exit 2 ;;
esac
