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

# a stop requested by another process (the driver of a parallel run asks its
# Ray actors to stop), see request_interrupt().
_requested = None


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

    if _active is not None and _active.signal_name is not None:
        return _active.signal_name
    return _requested


def request_interrupt(signal_name):
    """Marks sampling in this process as interrupted by the given signal,
    without a signal handler, e.g. in a Ray actor that the driver asked to
    stop. Model failures are then part of the interruption."""

    global _requested
    _requested = signal_name


def clear_interrupt():
    """Undoes request_interrupt()."""

    global _requested
    _requested = None


class AsyncInterrupted(Interrupted):
    """Interrupted, raised in a thread from another thread (see
    raise_in_thread()), which can only raise an exception class: the
    signal is the one passed to request_interrupt()."""

    def __init__(self, *args):
        super().__init__(args[0] if args else (interrupt_requested() or "SIGINT"))


def raise_in_thread(thread_id, exception_class=AsyncInterrupted):
    """Raises exception_class in the thread with the given id, as soon as it
    runs Python code again (a call into C, e.g. a sleep or a wait for a
    subprocess, is finished first). Returns whether the thread was found."""

    import ctypes

    found = ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id), ctypes.py_object(exception_class)
    )
    if found > 1:
        # more than one thread was affected, which must not happen: undo.
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), None)
        return False
    return found == 1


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

    def __init__(self, interrupt_signals=None, enabled=True, raise_immediately=True):
        """
        Parameters
        ----------
        interrupt_signals : dict or None, optional
            The signals and their modes, see tinyDA.sample().
        enabled : bool, optional
            Whether to install the handlers. Default is True.
        raise_immediately : bool, optional
            Whether an 'immediate' signal raises Interrupted from the
            handler (default), or only sets a flag that check() raises.
            The latter is needed where the main thread waits in code that
            does not handle exceptions from signal handlers, e.g. ray.wait().
        """
        self.modes = check_interrupt_signals(interrupt_signals)
        self.enabled = enabled
        self.raise_immediately = raise_immediately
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
            if self.raise_immediately:
                raise Interrupted(name)
            return

        # finish_iteration: only remember it; the samplers check it at the end
        # of each iteration.
        self.stop_requested = True
        if self.signal_name is None:
            self.signal_name = name

    @property
    def immediate_requested(self):
        """Whether a signal asked to stop at once."""
        return self._immediate

    def check(self):
        """Called at the end of each iteration (or, without
        raise_immediately, regularly): raises Interrupted if a signal asked
        to stop."""

        if self._immediate and not self.raise_immediately:
            raise Interrupted(self.signal_name)
        if self.stop_requested:
            raise Interrupted(self.signal_name, finished_iteration=True)
