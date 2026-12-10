"""The environment that keeps a run off every CUDA device (R6.152.8.1).

Tests and scripts that must not see a CUDA card take it from here, and from
nowhere else: NO_DEVICE, or no_device_env() for a whole environment.

The value is -1, the one that hides the device on both systems a release
builds for. Measured with runner --caps under a CUDA build, the variable
passed by subprocess as the tests pass it:

    CUDA_VISIBLE_DEVICES     Linux              Windows (driver 610.88, WDDM)
    unset                    the GPU            the GPU
    "" (empty)               no GPU             the GPU
    "-1"                     no GPU             no GPU

On Windows an empty value reaches the process (a child sees '') and the CUDA
driver still enumerates the card. tests/test_train.py had said so since the
1.5.2 gate, in its own comment beside its own -1, while the empty form was
copied into other tests by hand; a test written with it ran with the device
visible on Windows: tests/test_qwen4_qsa.py's device-start case
failed on it, and tests/test_fit_json.py's device-route case read the real
card. tests/test_no_device.py holds the value to the device on a host that
has one, and tests/test_ci_contracts.py fails a test, script, Makefile line or
checklist line that sets the variable empty again.

Where the runner is launched directly, --gpu off says the same thing to the
runner and needs no environment; this is for the processes that cannot be
told (a child the test does not launch itself, a device route held on
purpose, a library that reads the variable).
"""
import os

NO_DEVICE_VALUE = "-1"
NO_DEVICE = {"CUDA_VISIBLE_DEVICES": NO_DEVICE_VALUE}


def no_device_env(base=None, **extra):
    """A copy of base (os.environ by default) with no CUDA device visible, then extra on top."""
    env = dict(os.environ if base is None else base)
    env.update(NO_DEVICE)
    env.update(extra)
    return env
