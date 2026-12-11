// One stdout policy for every test binary (R6.152.8), called first in each test
// main (tests/test_ci_contracts.py holds every main to it).
//
// A test's stdout into a pipe or a file was block-buffered, and its stderr is
// not: a gate log captured with 2>&1 then had a line of the program's own
// stdout split by a stderr report written in between (test-populate:
// "ok: linu" + "populate: cached [mglru] (skipped: ...)" + "x: ...", the same
// split on every run), and the release gate's scan of that log could not
// match the stderr line. Line buffering writes each stdout line whole, in the
// order the program wrote it.
//
// Windows' C runtime treats _IOLBF as full buffering, so there the helper
// turns stdout's buffering off instead; each write then reaches the log as
// written.
#ifndef RUNNER_TEST_STDOUT_H
#define RUNNER_TEST_STDOUT_H
#include <stdio.h>

static inline void test_stdout_by_line(void) {
#ifdef _WIN32
    setvbuf(stdout, NULL, _IONBF, 0);
#else
    setvbuf(stdout, NULL, _IOLBF, 0);
#endif
}

#endif
