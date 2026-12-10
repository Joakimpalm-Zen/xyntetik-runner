"""The environment for a make that a test runs itself (R6.161.8).

A test that runs make is often itself running under make. `make T3=1 test-python`
hands T3=1 to every make a test starts, twice over:
- in MAKEFLAGS (and MAKEOVERRIDES), which every GNU make reads;
- as an environment variable T3=1, since GNU make exports a variable given on its
  command line to every recipe.

A nested make then built the configuration its caller had not asked for. In the
t3 job, PlatformDetection's Windows build with PORTABLE_MATH=0 planned the T3
(portable) math. The sampler check built its "default" binary as T3, so every
digest it read named itself "strict". test_ssm_precise's "default" case compiled
model.c with T3's flags, so the default build's contraction went unchecked.
tests/test_ci_contracts.py fails any make a test runs whose environment does not
come from here.

nested_make_env() is os.environ without make's own flag variables and without
the build configuration the Makefile reads from the environment. A test that
wants a configuration passes it on its own make command line (T3=1,
PORTABLE_MATH=1, STRICT=1), or in extra when it is an environment setting by
nature (CI=true).

OS is not configuration: it is the platform. The Makefile counts OS=Windows_NT as
Windows for a shell whose uname does not say so, so it stays. A test that stubs
the platform drops it by name (drop=("OS",)).
"""
import os

# make's own channel to a child make
MAKE_FLAG_VARIABLES = ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "GNUMAKEFLAGS", "MAKELEVEL",
                       "MAKE_TERMOUT", "MAKE_TERMERR")
# the build configuration the Makefile takes from the environment: the build flavor (T3), the warning policy
# (STRICT, and CI, which turns it on in CI) and the math (PORTABLE_MATH)
CONFIGURATION_VARIABLES = ("T3", "STRICT", "PORTABLE_MATH", "CI")


def nested_make_env(base=None, drop=(), **extra):
    """base (os.environ by default) without make's flag variables, the build configuration and the names in drop
    (case-insensitive: OS for a test that stubs the platform), then extra."""
    drop = {k.upper() for k in MAKE_FLAG_VARIABLES + CONFIGURATION_VARIABLES + tuple(drop)}
    env = {k: v for k, v in (os.environ if base is None else base).items() if k.upper() not in drop}
    env.update(extra)
    return env
