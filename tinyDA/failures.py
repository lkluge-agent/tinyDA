import time

from .exceptions import ModelEvaluationError, ConsecutiveFailuresError
from .link import FailedLink
from .interrupt import raise_if_interrupted

# the ways a chain can handle a failed model evaluation.
ON_MODEL_FAILURE_OPTIONS = ("reject", "raise")


class FailureTracker:

    """FailureTracker decides what happens when a model evaluation fails, and
    keeps a record of the failures of one chain, across all of its levels.

    With on_model_failure='reject', a failed evaluation is treated as a
    proposal with posterior -inf, i.e. it is rejected, and it is recorded in
    failed_evaluations. If max_consecutive_failures evaluations fail in a
    row, a tinyDA.ConsecutiveFailuresError is raised, since the model or the
    computing environment is then likely to be broken. Ordinary rejections
    do not count as failures, and any successful evaluation resets the count.

    With on_model_failure='raise', the tinyDA.ModelEvaluationError is raised
    straight away.

    Attributes
    ----------
    on_model_failure : str
        'reject' or 'raise'.
    max_consecutive_failures : int or None
        How many evaluations may fail in a row before sampling stops. None
        means there is no limit.
    consecutive_failures : int
        The number of evaluations that have failed in a row.
    failed_evaluations : list
        A list of dicts, one per failed evaluation, with keys 'iteration',
        'level', 'parameters', 'reason', 'error' and 'runtime'.
    iteration : int
        The current iteration of the chain, set by the chain.
    """

    # the failure record is part of the chain snapshots, see tinyDA.snapshot.
    _snapshot_recurse = True

    def __init__(self, on_model_failure="reject", max_consecutive_failures=3):
        """
        Parameters
        ----------
        on_model_failure : str, optional
            'reject' (default) or 'raise'.
        max_consecutive_failures : int or None, optional
            How many evaluations may fail in a row before sampling stops.
            Default is 3. None means there is no limit.
        """

        if on_model_failure not in ON_MODEL_FAILURE_OPTIONS:
            raise ValueError(
                "on_model_failure must be one of {}, not {!r}.".format(
                    ON_MODEL_FAILURE_OPTIONS, on_model_failure
                )
            )
        if max_consecutive_failures is not None and max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1, or None.")

        self.on_model_failure = on_model_failure
        self.max_consecutive_failures = max_consecutive_failures
        self.consecutive_failures = 0
        self.failed_evaluations = []
        self.iteration = 0

        # the records of the current streak of failures in a row.
        self.recent_failures = []

    @property
    def rejects(self):
        """Whether failed evaluations are rejected (rather than raised)."""
        return self.on_model_failure == "reject"

    @property
    def n_failed(self):
        """The total number of failed evaluations."""
        return len(self.failed_evaluations)

    def success(self):
        """Registers a successful evaluation, which resets the count of
        failures in a row."""
        self.consecutive_failures = 0
        self.recent_failures = []

    def failure(self, error, level=0, prior=None, start_time=None):
        """Registers a failed evaluation.

        Parameters
        ----------
        error : tinyDA.ModelEvaluationError
            The error raised by the failed evaluation.
        level : int, optional
            The level of the model that failed. Default is 0.
        prior : float or None, optional
            The prior log-density at the failed parameters, if known.
        start_time : float or None, optional
            time.perf_counter() at the start of the evaluation, to record
            how long the failed evaluation took.

        Returns
        ----------
        tinyDA.FailedLink
            A link with posterior -inf, standing in for the failed proposal.

        Raises
        ----------
        tinyDA.ModelEvaluationError
            If on_model_failure is 'raise'.
        tinyDA.ConsecutiveFailuresError
            If max_consecutive_failures evaluations have failed in a row.
        """

        # a failure after a signal is part of the interruption (the signal
        # usually reaches the model as well): it is rolled back, not
        # rejected or recorded.
        raise_if_interrupted(error)

        # in 'raise' mode, and when a coarser level has already given up,
        # the error is passed on.
        if not self.rejects or isinstance(error, ConsecutiveFailuresError):
            raise error

        runtime = None if start_time is None else time.perf_counter() - start_time

        record = {
            "iteration": self.iteration,
            "level": level,
            "parameters": error.parameters,
            "reason": error.reason,
            "error": str(error),
            "runtime": runtime,
        }
        self.failed_evaluations.append(record)
        self.recent_failures = self.recent_failures + [record]
        self.consecutive_failures += 1

        if (
            self.max_consecutive_failures is not None
            and self.consecutive_failures >= self.max_consecutive_failures
        ):
            raise ConsecutiveFailuresError(
                "{} model evaluations failed in a row (max_consecutive_failures={}). "
                "The model or the computing environment is likely broken. "
                "Last error: {}".format(
                    self.consecutive_failures, self.max_consecutive_failures, error
                ),
                error.parameters,
                n_failures=self.consecutive_failures,
                failed_evaluations=list(self.recent_failures),
            ) from error

        return FailedLink.from_error(error, -float("inf") if prior is None else prior)


def create_initial_link(posterior, initial_parameters, tracker, max_initial_draws, level=0):
    """Creates the first link of a chain. If the evaluation fails and the
    initial parameters were not given by the user, new initial parameters
    are drawn from the prior, up to max_initial_draws times in total.

    Parameters
    ----------
    posterior : tinyDA.Posterior
        The posterior used to create the link. Its prior is used for new
        draws.
    initial_parameters : numpy.ndarray or None
        Initial parameters given by the user, or None to draw them from the
        prior.
    tracker : tinyDA.failures.FailureTracker
        The failure tracker of the chain.
    max_initial_draws : int
        How many draws from the prior to try.
    level : int, optional
        The level of the posterior, for the failure record. Default is 0.

    Returns
    ----------
    tuple
        The initial parameters and the initial link.
    """

    return create_initial_links(
        lambda parameters: posterior.create_link(parameters),
        posterior.prior,
        initial_parameters,
        tracker,
        max_initial_draws,
        level,
    )


def create_initial_links(create, prior, initial_parameters, tracker, max_initial_draws, level=0):
    """Like create_initial_link, but with a custom function that creates
    everything that depends on the initial parameters (for example the
    links on all levels of a multilevel chain). The function must raise
    tinyDA.ModelEvaluationError if an evaluation fails.

    Returns
    ----------
    tuple
        The initial parameters and the output of create.
    """

    # parameters given by the user are not replaced, and in 'raise' mode
    # nothing is redrawn.
    if initial_parameters is not None or not tracker.rejects:
        if initial_parameters is None:
            initial_parameters = prior.rvs()
        try:
            return initial_parameters, create(initial_parameters)
        except ModelEvaluationError as error:
            raise_if_interrupted(error)
            raise ModelEvaluationError(
                "The model evaluation failed at the initial parameters {}, so the "
                "chain cannot start. Choose other initial parameters. "
                "Error: {}".format(initial_parameters, error),
                initial_parameters,
                error.reason,
            ) from error

    for draw in range(max_initial_draws):
        initial_parameters = prior.rvs()
        start_time = time.perf_counter()
        try:
            return initial_parameters, create(initial_parameters)
        except ModelEvaluationError as error:
            raise_if_interrupted(error)
            last_error = error
            runtime = time.perf_counter() - start_time
            tracker.failed_evaluations.append(
                {
                    "iteration": 0,
                    "level": level,
                    "parameters": initial_parameters,
                    "reason": error.reason,
                    "error": str(error),
                    "runtime": runtime,
                }
            )

    raise ModelEvaluationError(
        "The model evaluation failed at {} initial parameters drawn from the "
        "prior, so the chain cannot start. Last error: {}".format(
            max_initial_draws, last_error
        ),
        last_error.parameters,
        last_error.reason,
    ) from last_error
