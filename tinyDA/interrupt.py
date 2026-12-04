"""Graceful exit on signals (Ctrl-C, the SIGTERM of a job scheduler at the
end of the wall time, or an early warning such as SIGUSR1).

While tinyDA.sample() or tinyDA.resume() samples, they catch the signals in
interrupt_signals, stop, save the state of the sampler to a checkpoint and
return the samples so far. Each signal has a mode:

* 'immediate': stop at once. The iteration in progress is rolled back to the
  last complete one (see tinyDA.snapshot), so a model run in progress is
  thrown away. This fits a short grace period, e.g. the 30 seconds between
  SIGTERM and SIGKILL of SLURM.
* 'finish_iteration': finish the iteration in progress, then stop. No model
  run is thrown away. An 'immediate' signal that comes later still stops at
  once.

A second 'immediate' signal (e.g. pressing Ctrl-C again while the
checkpoint is written) restores the previous handlers and raises
KeyboardInterrupt, so the process can always be stopped.

A model evaluation that fails after a signal was received is part of the
interruption (the signal usually reaches the external model processes as
well, which then die): it is rolled back, not rejected or recorded as a
failure.

Handlers are only installed in the main thread, and the previous handlers
are restored afterwards. Signals that the platform does not have (e.g.
SIGUSR1 on Windows) are skipped.
"""

import signal
import threading

# the default signals and what they do.
DEFAULT_INTERRUPT_SIGNALS = {
    "SIGINT": "immediate",
    "SIGTERM": "immediate",
    "SIGUSR1": "finish_iteration",
}

INTERRUPT_MODES = ("immediate", "finish_iteration")

# the interrupt handler that is active in this process, if any.
_active = None


class Interrupted(BaseException):
    """Raised inside tinyDA when sampling is interrupted by a signal. It is a
    BaseException, so that it passes through model wrappers that catch
    Exception, and it never reaches the user: tinyDA.sample() saves and
    returns instead.

    Attributes
    ----------
    signal_name : str
        The name of the signal, e.g. 'SIGTERM'.
    finished_iteration : bool
        True if the iteration in progress was finished before stopping
        ('finish_iteration'), False if it was rolled back ('immediate').
    """

    def __init__(self, signal_name, finished_iteration=False):
        super().__init__(signal_name)
        self.signal_name = signal_name
        self.finished_iteration = finished_iteration

    def __reduce__(self):
        return (self.__class__, (self.signal_name, self.finished_iteration))

    def __str__(self):
        how = "after finishing the iteration" if self.finished_iteration else "immediately"
        return "interrupted by {} ({})".format(self.signal_name, how)


def check_interrupt_signals(interrupt_signals):
    """Returns the signals and their modes, checking the modes. None gives
    the defaults."""

    if interrupt_signals is None:
        return dict(DEFAULT_INTERRUPT_SIGNALS)
    if not isinstance(interrupt_signals, dict):
        raise TypeError(
            "interrupt_signals must be a dict of signal names and modes, e.g. "
            "{}.".format(DEFAULT_INTERRUPT_SIGNALS)
        )
    for name, mode in interrupt_signals.items():
        if mode not in INTERRUPT_MODES:
            raise ValueError(
                "The mode of {} must be one of {}, not {!r}.".format(
                    name, INTERRUPT_MODES, mode
                )
            )
    return dict(interrupt_signals)


def interrupt_requested():
    """Returns the name of the signal that interrupts sampling in this
    process, or None."""

    return _active.signal_name if _active is not None else None


def raise_if_interrupted(error=None):
    """Raises Interrupted if sampling is being interrupted, e.g. because a
    model evaluation failed when the signal also reached the model. The
    iteration is then rolled back, rather than the failure being rejected."""

    name = interrupt_requested()
    if name is not None:
        raise Interrupted(name) from error


class GracefulInterrupt:
    """Context manager that catches the given signals while sampling.

    Attributes
    ----------
    signal_name : str or None
        The name of the first signal that was received.
    stop_requested : bool
        Whether a signal asked to stop after the iteration in progress.
    """

    def __init__(self, interrupt_signals=None, enabled=True):
        self.modes = check_interrupt_signals(interrupt_signals)
        self.enabled = enabled
        self.signal_name = None
        self.stop_requested = False
        self._immediate = False
        self._previous = {}

    def __enter__(self):
        global _active

        if not self.enabled or threading.current_thread() is not threading.main_thread():
            return self

        for name in self.modes:
            signum = getattr(signal, name, None)
            if not isinstance(signum, signal.Signals):
                continue
            try:
                self._previous[signum] = signal.signal(signum, self._handle)
            except (OSError, ValueError, RuntimeError):
                # signals that cannot be caught (e.g. SIGKILL).
                continue

        if self._previous:
            self._outer = _active
            _active = self
        return self

    def __exit__(self, *exc_info):
        self.restore()
        return False

    def restore(self):
        """Restores the previous signal handlers."""

        global _active

        if not self._previous:
            return
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous = {}
        if _active is self:
            _active = self._outer

    def _handle(self, signum, frame):
        name = signal.Signals(signum).name
        mode = self.modes.get(name, "immediate")

        if mode == "immediate":
            if self._immediate:
                # the second time: let the user force the process to stop.
                self.restore()
                raise KeyboardInterrupt(
                    "{} received again while stopping; the state may not have been saved.".format(name)
                )
            self._immediate = True
            self.signal_name = name
            raise Interrupted(name)

        # finish_iteration: only remember it; the samplers check it at the end
        # of each iteration.
        self.stop_requested = True
        if self.signal_name is None:
            self.signal_name = name

    def check(self):
        """Called at the end of each iteration: raises Interrupted if a
        signal asked to stop after the iteration."""

        if self.stop_requested:
            raise Interrupted(self.signal_name, finished_iteration=True)
