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
# -k is a letter of an option cluster: MAKEFLAGS' first word when it has no dash (`k`, `ks`, 3.81's
# `kI /some/kit`), or a single-dash word (a 3.81 sub-make's ` --no-print-directory -kI /some/kit`).
# An option that takes an argument ends its cluster, and its argument (the rest of the word, or
# the next word) is never read for a k: `-I/some/kit` is not -k. -S turns -k off.
keep=
skip=
num=
first=y
set -f
for w in $MAKEFLAGS; do
  if [ -n "$skip" ]; then skip=; first=; continue; fi
  if [ -n "$num" ]; then
    num=
    case "$w" in (*[!0-9.]*|'') ;; (*) first=; continue ;; esac
  fi
  case "$w" in
    (--) break ;;            # what follows is command-line variables
    (--*|*=*) first=; continue ;;
    (-*) letters=${w#-} ;;
    (*) if [ -n "$first" ]; then letters=$w; else first=; continue; fi ;;
  esac
  first=
  while [ -n "$letters" ]; do
    c=${letters%"${letters#?}"}
    letters=${letters#?}
    case "$c" in
      (k) keep=y ;;
      (S) keep= ;;
      ([CfIoWEO]) [ -z "$letters" ] && skip=y; letters= ;;   # its argument: the rest, or the next word
      ([jl]) [ -z "$letters" ] && num=y; letters= ;;         # an optional number, likewise
    esac
  done
done
set +f
if [ -n "$keep" ] && [ -n "$GATE_FAILURES" ]; then
  printf '%s\t%s\n' "$rc" "$(printf '%s' "$line" | tr '\n\t' '  ' | cut -c1-240)" >> "$GATE_FAILURES"
  exit 0
fi
exit "$rc"
