class ModelEvaluationError(RuntimeError):
    """Raised when a model or likelihood evaluation fails, so that no
    log-likelihood can be computed for the given parameters.

    This covers a forward model that raises an exception, a forward model
    that returns nothing (``None``), for example because the output files of
    an external code could not be read, a likelihood that raises an
    exception, and a likelihood that evaluates to NaN.

    Attributes
    ----------
    message : str
        A description of the failure.
    parameters : numpy.ndarray or None
        The parameters at which the evaluation failed.
    reason : str or None
        A short code for the kind of failure: 'model_exception',
        'no_output', 'likelihood_exception' or 'nan_likelihood'.
    """

    def __init__(self, message, parameters=None, reason=None):
        super().__init__(message)
        self.message = message
        self.parameters = parameters
        self.reason = reason

    def __reduce__(self):
        # keep all attributes when the exception is pickled, e.g. when it is
        # passed back from a Ray actor.
        return (
            self.__class__,
            (self.message, self.parameters, self.reason),
            {"__cause__": self.__cause__} if self.__cause__ is not None else None,
        )

    def __setstate__(self, state):
        if state:
            for key, value in state.items():
                setattr(self, key, value)

    def __str__(self):
        return self.message


class SamplingInterrupted(Exception):
    """Raised when sampling stopped before all iterations were completed,
    either because a model evaluation failed or because the process was
    interrupted. The state of the sampler has been saved to a checkpoint,
    from which sampling can be resumed.

    Attributes
    ----------
    message : str
        A description of why sampling stopped.
    checkpoint_path : str or None
        The path of the checkpoint that was written.
    result : dict or None
        The samples collected before sampling stopped.
    """

    def __init__(self, message, checkpoint_path=None, result=None):
        super().__init__(message)
        self.message = message
        self.checkpoint_path = checkpoint_path
        self.result = result

    def __reduce__(self):
        return (
            self.__class__,
            (self.message, self.checkpoint_path, self.result),
        )

    def __str__(self):
        return self.message


class ConsecutiveFailuresError(ModelEvaluationError):
    """Raised when too many model evaluations in a row have failed. This
    usually means that the model or the computing environment is broken,
    rather than that the proposed parameters are bad.

    Attributes
    ----------
    message : str
        A description of the failure.
    parameters : numpy.ndarray or None
        The parameters of the last failed evaluation.
    reason : str
        Always 'consecutive_failures'.
    n_failures : int
        The number of failed evaluations in a row.
    failed_evaluations : list
        The records of the failed evaluations in a row (see
        tinyDA.failures.FailureTracker). The chain is rolled back to its
        last complete iteration, which removes the records of the failures
        in the unfinished iteration from the chain, so they are kept here.
    """

    def __init__(
        self,
        message,
        parameters=None,
        reason="consecutive_failures",
        n_failures=0,
        failed_evaluations=None,
    ):
        super().__init__(message, parameters, reason)
        self.n_failures = n_failures
        self.failed_evaluations = failed_evaluations or []

    def __reduce__(self):
        return (
            self.__class__,
            (
                self.message,
                self.parameters,
                self.reason,
                self.n_failures,
                self.failed_evaluations,
            ),
            {"__cause__": self.__cause__} if self.__cause__ is not None else None,
        )
