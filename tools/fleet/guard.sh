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
        # An unlocked edit is a RISK; whether it landed is a different question,
        # and one nobody will run by hand at the moment it matters. Answer it here.
        case "$p" in crates/*) "$0" lost "$p" 2>/dev/null | sed 's/^/                 /' ;; esac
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

  lost)
    # "Was anything LOST" is a different question from "was this locked", and only
    # the second had an answer: an unlocked edit reports a RISK, never whether the
    # risk landed. So a harmless refactor and a clobber produced the same warning.
    #
    # THIS COMPARES NAMES, NOT TEXT, and that is the whole design. Three textual
    # versions of this check were wrong in three different ways: exact lines flagged
    # a line that was merely EXTENDED; whitespace-stripped runs still flagged one
    # rustfmt had reflowed AND given a trailing comma. Formatting rewrites text
    # constantly and means nothing, so no textual measure can separate reformatting
    # from deletion. Declared names survive every reformatting there is, and a lost
    # `#[test] fn` or `pub fn` is exactly the loss worth alarming about - it is also
    # the "green suite because the tests were deleted" failure this repo already
    # names in its own rules.
    p="${2:?a path}"
    [ -f "$p" ] || { echo "no such file: $p"; exit 1; }
    mt=$(stat -c%Y "$p")
    ref=$(git for-each-ref --format='%(refname)' refs/fleet/snap 2>/dev/null \
          | awk -F/ -v t="$mt" '{split($4,a,"-"); if (a[1]+0 <= t) print}' \
          | sort -t- -k1 -n | tail -1)
    # `<=`, not `<`: acquires snapshot constantly, so one lands in the SAME SECOND
    # as the edit routinely, and strictly-older found nothing to compare - a clean
    # bill of health on exactly the fast-moving case this exists for.
    if [ -z "$ref" ]; then
      ref=$(git for-each-ref --format='%(refname)' refs/fleet/snap 2>/dev/null | sort -t- -k1 -n | tail -1)
      [ -n "$ref" ] || { echo "no snapshots at all - nothing to compare"; exit 1; }
      echo "(no snapshot predates $p; using the newest available)"
    fi
    git show "$ref:$p" > /dev/null 2>&1 || { echo "$p not in $ref"; exit 1; }
    echo "comparing $p against $ref"
    python3 - "$ref" "$p" <<'PY'
import re, subprocess, sys, pathlib
ref, path = sys.argv[1], sys.argv[2]
DECL = re.compile(r"\b(?:fn|struct|enum|trait|type|const|static|mod|macro_rules!)\s+([A-Za-z_][A-Za-z0-9_]*)")
names = lambda t: set(DECL.findall(t))
old = names(subprocess.run(["git","show",f"{ref}:{path}"],capture_output=True,text=True).stdout)
cur = names(pathlib.Path(path).read_text(errors="ignore"))
missing = old - cur
if missing:
    # Moved to another file is a refactor, not a loss.
    tree = "".join(f.read_text(errors="ignore") for f in pathlib.Path("crates").rglob("*.rs"))
    elsewhere = names(tree)
    missing = {n for n in missing if n not in elsewhere}
gone = sorted(missing)
for n in gone:
    print(f"  VANISHED: `{n}` was declared here and is now declared nowhere in crates/")
if not gone:
    print(f"NOTHING LOST - every item declared in {path} still exists in crates/")
    sys.exit(0)
print(f"{len(gone)} declaration(s) existed before this write and are now nowhere.")
print(f"recover with:  git show {ref}:{path}")
sys.exit(2)
PY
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

  *) echo "usage: guard.sh {snap|baseline|check|lost|restore|list|health}"; exit 2 ;;
esac
