"""Forward models and likelihoods that fail in controlled ways, for testing
how tinyDA handles failed evaluations. They are defined at module level so
that they can be pickled."""

import numpy as np


def identity_model(theta):
    return np.array(theta, dtype=float)


class FailingModel:
    """Wraps a forward model and raises a RuntimeError on the given call
    numbers (counted from 1). It does not use the random number generator."""

    def __init__(self, base=identity_model, fail_on_calls=()):
        self.base = base
        self.fail_on_calls = set(fail_on_calls)
        self.calls = 0

    def __call__(self, theta):
        self.calls += 1
        if self.calls in self.fail_on_calls:
            raise RuntimeError("simulated model crash on call {}".format(self.calls))
        return self.base(theta)


class NoneModel(FailingModel):
    """Returns None on the given call numbers, like an external code whose
    output files cannot be read."""

    def __call__(self, theta):
        self.calls += 1
        if self.calls in self.fail_on_calls:
            return None
        return self.base(theta)


class NaNModel(FailingModel):
    """Returns NaN output on the given call numbers, which gives a NaN
    log-likelihood."""

    def __call__(self, theta):
        self.calls += 1
        output = self.base(theta)
        if self.calls in self.fail_on_calls:
            return np.full_like(output, np.nan)
        return output


class RegionFailingModel:
    """Raises a RuntimeError wherever theta[index] > threshold."""

    def __init__(self, base=identity_model, index=0, threshold=1.0):
        self.base = base
        self.index = index
        self.threshold = threshold

    def __call__(self, theta):
        if theta[self.index] > self.threshold:
            raise RuntimeError("simulated failure in parameter region")
        return self.base(theta)


class RaisingLikelihood:
    """A likelihood whose loglike always raises."""

    def loglike(self, x):
        raise ValueError("simulated likelihood failure")


class ConstantLikelihood:
    """A likelihood that always returns the given value."""

    def __init__(self, value):
        self.value = value

    def loglike(self, x):
        return self.value


def every_nth_call(n, start=None, stop=100000):
    """The call numbers n, 2n, 3n, ... (from start, if given), for use as
    fail_on_calls."""
    return set(range(n if start is None else start, stop, n))


class RegionMinusInfLikelihood:
    """Wraps a likelihood and returns -inf wherever x[index] > threshold.
    With the identity model, this rejects the same proposals as
    RegionFailingModel, without any failed evaluations."""

    def __init__(self, base, index=0, threshold=1.0):
        self.base = base
        self.index = index
        self.threshold = threshold

    def loglike(self, x):
        if x[self.index] > self.threshold:
            return -np.inf
        return self.base.loglike(x)


class UnpicklableModel:
    """A working model that cannot be pickled, like a model that holds an
    open connection to an external code."""

    def __init__(self, base=identity_model):
        import threading

        self.base = base
        self.lock = threading.Lock()

    def __call__(self, theta):
        return self.base(theta)


class UnpicklableError(Exception):
    """An exception that cannot be pickled: it needs two arguments, but only
    passes one to Exception."""

    def __init__(self, code, detail):
        super().__init__("code {}: {}".format(code, detail))
        self.code = code
        self.detail = detail


class CopyingModel(FailingModel):
    """A working model that copies a file on the given calls, e.g. to keep
    the periodic checkpoint as it was at that time, as if the process had
    been killed then."""

    def __init__(self, base, copy_on_calls, source, target):
        super().__init__(base, ())
        self.copy_on_calls = set(copy_on_calls)
        self.source = source
        self.target = target
        self.copied = []

    def __call__(self, theta):
        import os
        import shutil

        self.calls += 1
        if self.calls in self.copy_on_calls and os.path.exists(self.source):
            shutil.copy(self.source, self.target)
            self.copied.append(self.calls)
        return self.base(theta)


class SignalingModel(FailingModel):
    """A working model that sends signals to its own process on the given
    calls ({call: [signal names]}), as a user or a job scheduler would. With
    then_raise, it raises afterwards, like an external model that was
    killed by the same signal. It records the handlers it sees."""

    def __init__(self, base, signals, then_raise=False):
        super().__init__(base, ())
        self.signals = {call: list(names) for call, names in signals.items()}
        self.then_raise = then_raise
        self.handlers = []

    def __call__(self, theta):
        import os
        import signal

        self.calls += 1
        self.handlers.append(signal.getsignal(signal.SIGTERM))
        names = self.signals.get(self.calls, [])
        for name in names:
            os.kill(os.getpid(), getattr(signal, name))
            # give Python the chance to run the handler.
            signal.getsignal(getattr(signal, name))
        if names and self.then_raise:
            raise RuntimeError("killed by {}".format(names))
        return self.base(theta)


class CatchingModel(SignalingModel):
    """Like SignalingModel, but it catches everything, also the
    interruption, and returns None, like a careless model wrapper."""

    def __call__(self, theta):
        try:
            return super().__call__(theta)
        except BaseException:
            return None


class OnceModel(FailingModel):
    """A working model that does something once across all processes (the
    Ray actors each have their own copy of the model): on the given call,
    the first copy that removes the token file raises, exits its process,
    or sends a signal to the driver (target_pid), then optionally sleeps."""

    def __init__(self, base, call, token, action="raise", signal_name=None,
                 target_pid=None, sleep=0.0, delay=0.0):
        super().__init__(base, ())
        self.call = call
        self.token = str(token)
        self.action = action
        self.signal_name = signal_name
        self.target_pid = target_pid
        self.sleep = sleep
        self.delay = delay
        with open(self.token, "w") as file:
            file.write("token")

    def _claim(self):
        import os

        try:
            os.remove(self.token)
            return True
        except FileNotFoundError:
            return False

    def __call__(self, theta):
        import os
        import signal
        import time

        self.calls += 1
        # slow enough that the chains are still running when the driver
        # reacts.
        time.sleep(self.delay)
        if self.calls == self.call and self._claim():
            if self.action == "raise":
                raise RuntimeError("simulated model crash")
            if self.action == "exit":
                os._exit(1)
            if self.action == "signal":
                os.kill(self.target_pid, getattr(signal, self.signal_name))
                time.sleep(self.sleep)
        return self.base(theta)


class LocalFailingModel(FailingModel):
    """Like FailingModel, but it only fails in the process that created it,
    not in copies sent to Ray actors (e.g. MultipleTry's remote
    posteriors)."""

    def __init__(self, base=identity_model, fail_on_calls=()):
        import os

        super().__init__(base, fail_on_calls)
        self.pid = os.getpid()

    def __call__(self, theta):
        import os

        if os.getpid() != self.pid:
            return self.base(theta)
        return super().__call__(theta)
