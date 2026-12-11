#!/bin/sh
# The last line of a gate target run through scripts/gate-shell.sh (R6.161.6):
# under `make -k` the gates that failed were recorded and the recipe went on;
# this names each one and fails the target, so `make -k` still exits non-zero.
#   gate-summary.sh FAILURES_FILE TARGET
f=$1
target=$2
[ -s "$f" ] || exit 0
n=$(wc -l < "$f" | tr -d ' ')
echo "gate summary: $n gate(s) failed in $target under make -k:"
while IFS="$(printf '\t')" read -r rc cmd; do
  echo "  FAILED (exit $rc): $cmd"
done < "$f"
exit 1
