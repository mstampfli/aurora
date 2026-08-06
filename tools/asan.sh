#!/usr/bin/env bash
#
# Run aurora-runtime's and aurora-codegen's tests under AddressSanitizer and
# LeakSanitizer, and FAIL if either says anything.
#
# WHY THIS FILE EXISTS
#
# Aurora hands compiled code raw interior pointers out of three hand-rolled bump
# allocators, and its whole defect history (AUDIT 1, 3, 7, 8, 23, 25) is in that
# machinery. Until this script there was no repeatable way to point a sanitiser
# at it: nothing in crates/, tools/, CONTRIBUTING.md or ARCHITECTURE.md
# contained the string "asan" or "sanitize", so AUDIT item 12 could only ever be
# closed by a one-off shell command that nobody could run twice.
#
# WHAT IT IS NOT
#
# It is not proof on its own. A sanitiser cannot see inside a bump allocator -
# to it the arena is one live Vec<u8>, so an overrun from one slot into the next
# is inside a live object. The runtime therefore tells ASan what it is doing,
# through crates/aurora-runtime/src/asan.rs; a clean run of this script means
# something only because that instrumentation exists. Reading "0 reports"
# without it is the proxy-for-proof mistake this repo has paid for before.
#
# WHY A SEPARATE TARGET DIRECTORY, ALWAYS
#
# -Zsanitizer=address is a RUSTFLAG. Setting it in the shared target/ changes
# the fingerprint of every crate in the graph, so the next ordinary `cargo test`
# rebuilds the world - and on a machine with several people or agents building
# in one checkout that is everyone's next build, not just yours. So this script
# uses its own CARGO_TARGET_DIR and never touches target/. Override it with
# AURORA_ASAN_TARGET_DIR if you want it somewhere else; the default is
# qa_tmp/asan-target, which is already ignored.
#
# USAGE
#
#   tools/asan.sh                  both passes, every runtime+codegen test binary
#   tools/asan.sh -k region        only test binaries whose name contains "region"
#   AURORA_ASAN_JOBS=8 tools/asan.sh
#
# Exit status is 0 only if every binary exited 0 AND no ASan/LSan report was
# printed by any of them. Logs land in $OUT (printed at the end) so a report can
# be read after the fact.

set -uo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 1

FILTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    -k|--filter) FILTER="${2-}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "asan.sh: unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
done

TARGET_DIR="${AURORA_ASAN_TARGET_DIR:-$ROOT/qa_tmp/asan-target}"
OUT="$TARGET_DIR/logs"
TRIPLE="${AURORA_ASAN_TRIPLE:-x86_64-unknown-linux-gnu}"
JOBS="${AURORA_ASAN_JOBS:-4}"

# The sanitiser needs nightly: -Zsanitizer is not on stable.
if ! rustup toolchain list 2>/dev/null | grep -q '^nightly'; then
  echo "asan.sh: no nightly toolchain. Install one:" >&2
  echo "         rustup toolchain install nightly" >&2
  exit 1
fi

# A backtrace without a symbolizer is a list of hex addresses, which is a report
# nobody can act on. Find one rather than assume a path.
SYMBOLIZER="${ASAN_SYMBOLIZER_PATH:-}"
if [ -z "$SYMBOLIZER" ]; then
  for c in llvm-symbolizer llvm-symbolizer-19 llvm-symbolizer-18 llvm-symbolizer-17; do
    if p=$(command -v "$c" 2>/dev/null); then SYMBOLIZER="$p"; break; fi
  done
fi
if [ -z "$SYMBOLIZER" ]; then
  echo "asan.sh: WARNING - no llvm-symbolizer found; stacks will be raw addresses." >&2
fi

mkdir -p "$OUT" || exit 1

echo "asan.sh: target dir $TARGET_DIR (never target/ - see the header)"
echo "asan.sh: building aurora-runtime + aurora-codegen tests under -Zsanitizer=address"

BUILD_JSON="$TARGET_DIR/build.json"
BUILD_LOG="$TARGET_DIR/build.log"

# --no-run so the build and the run are separate steps: a build failure must not
# be reported as a sanitiser verdict. --message-format=json is how the binary
# paths are learned; hashed file names make globbing for them unreliable and
# stale binaries from an earlier build are exactly how a "clean" run gets
# reported for code that was never compiled.
#
# Redirected, never piped: `cargo ... | tee` reports tee's status.
RUSTFLAGS="-Zsanitizer=address" \
RUSTDOCFLAGS="-Zsanitizer=address" \
CARGO_TARGET_DIR="$TARGET_DIR" \
  nice -n19 cargo +nightly test --no-run \
    -p aurora-runtime -p aurora-codegen \
    --features aurora-runtime/sanitizer \
    --target "$TRIPLE" -j "$JOBS" \
    --message-format=json \
    > "$BUILD_JSON" 2> "$BUILD_LOG"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "asan.sh: BUILD FAILED (exit $rc). Last lines of $BUILD_LOG:" >&2
  tail -40 "$BUILD_LOG" >&2
  exit "$rc"
fi

mapfile -t BINS < <(python3 - "$BUILD_JSON" "$FILTER" <<'PY'
import json, os, sys
path, filt = sys.argv[1], sys.argv[2]
seen = []
with open(path, "r", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        exe = m.get("executable")
        if not exe or not m.get("profile", {}).get("test"):
            continue
        if filt and filt not in os.path.basename(exe):
            continue
        if exe not in seen:
            seen.append(exe)
for e in seen:
    print(e)
PY
)

if [ "${#BINS[@]}" -eq 0 ]; then
  echo "asan.sh: no test binaries were built - refusing to report a clean run." >&2
  exit 1
fi
echo "asan.sh: ${#BINS[@]} test binaries"

# Common to both passes.
#   detect_stack_use_after_return  catches a returned pointer into a dead frame
#   strict_string_checks           the interned-string path is str-heavy
#   abort_on_error=0               so one binary's report does not hide the rest
COMMON_OPTS="detect_stack_use_after_return=1:strict_string_checks=1:abort_on_error=0:symbolize=1"

fail_bins=0
report_bins=0
total=0

run_pass() {
  local name="$1" opts="$2"
  echo
  echo "=== pass: $name ==="
  local b n log rc reports
  for b in "${BINS[@]}"; do
    n=$(basename "$b" | sed 's/-[0-9a-f]\{8,\}$//')
    log="$OUT/$name.$n.log"
    # Redirect, then read the log. Never pipe the thing whose status matters:
    # `$b | tail` reports tail's status, and a red run once came back as 0.
    AURORA_HEADLESS=1 \
    AURORA_TEST_FBX_DIR="${AURORA_TEST_FBX_DIR:-}" \
    AURORA_SKIP_FIXTURE_TESTS="${AURORA_SKIP_FIXTURE_TESTS:-1}" \
    ASAN_OPTIONS="$COMMON_OPTS:$opts" \
    ASAN_SYMBOLIZER_PATH="$SYMBOLIZER" \
      nice -n19 "$b" --test-threads=2 > "$log" 2>&1
    rc=$?
    # grep -c on a redirected file: nothing whose status matters is piped.
    reports=$(grep -c 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer' "$log")
    total=$((total + 1))
    if [ "$reports" -ne 0 ]; then
      report_bins=$((report_bins + 1))
      echo "  REPORT  $n  ($reports sanitiser report(s), exit $rc)  $log"
    elif [ "$rc" -ne 0 ]; then
      fail_bins=$((fail_bins + 1))
      echo "  FAIL    $n  (exit $rc, no sanitiser report)  $log"
    else
      echo "  ok      $n"
    fi
  done
}

# Two passes, because they answer different questions and the leak pass is the
# noisy one: pass 1 is memory ERRORS only, so a use-after-free cannot be lost in
# a screen of leak stacks; pass 2 turns leak detection on.
run_pass errors "detect_leaks=0"
run_pass leaks  "detect_leaks=1"

echo
echo "asan.sh: $total binary run(s); $report_bins with sanitiser reports, $fail_bins other failures"
echo "asan.sh: logs in $OUT"

if [ "$report_bins" -ne 0 ] || [ "$fail_bins" -ne 0 ]; then
  echo "asan.sh: RED"
  exit 1
fi
echo "asan.sh: GREEN"
