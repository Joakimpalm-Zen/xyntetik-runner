#!/bin/sh
# make's SHELL for the gate targets built as one chained recipe (test-gates-core,
# test-gates-batch, test-gates, test-metal, test; R6.161.6).
#
# make runs each recipe line as `$(SHELL) -c 'LINE'`. This runs it with /bin/sh
# exactly as make's default shell would, and returns its status unchanged, so a
# plain `make` still stops at the first failing gate. Under `make -k` (k among
# MAKEFLAGS' short flags) a failing line is recorded in $GATE_FAILURES and the
# recipe goes on to the gates after it; the target's last line
# (scripts/gate-summary.sh) names every recorded failure and exits non-zero.
# Without this a chained recipe ended at its first red line even under -k, and
# every gate after it went unrun and unreported.
/bin/sh "$@"
rc=$?
[ "$rc" -eq 0 ] && exit 0
for line do :; done        # the last argument is the recipe line
case "$line" in
  *gate-summary.sh*) exit "$rc" ;;   # the summary's own verdict is never swallowed
esac
keep=
set -f
for w in $MAKEFLAGS; do
  case "$w" in
    (--) break ;;            # what follows is command-line variables
    (--*|*=*) ;;
    (*k*) keep=y; break ;;
  esac
done
set +f
if [ -n "$keep" ] && [ -n "$GATE_FAILURES" ]; then
  printf '%s\t%s\n' "$rc" "$(printf '%s' "$line" | tr '\n\t' '  ' | cut -c1-240)" >> "$GATE_FAILURES"
  exit 0
fi
exit "$rc"
