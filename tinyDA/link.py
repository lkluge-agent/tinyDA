import numpy as np


class Link:

    """The Link class holds all relevant information about an MCMC sample, i.e.
    parameters, prior log-desnity, model output, log-likelihood and possibly a
    Quantity of Interest (QoI)

    Attributes
    ----------
    parameters : numpy.ndarray
        The parameters used to generate the sample
    prior : float
        The prior log-density
    model_output : numpy.ndarray
        The model output
    likelihood : float
        The log-likelihood of the data, given the parameters.
    qoi : any
        A Quantity of Interest.
    posterior : float
        The (unnormalised) posterior density.
    failed : bool
        Whether the model or likelihood evaluation failed for this sample.
        Always False for a Link, see tinyDA.FailedLink.
    """

    failed = False

    def __init__(self, parameters, prior, model_output, likelihood, qoi=None):

        """
        Parameters
        ----------
        parameters : numpy.ndarray
            The parameters used to generate the sample
        prior : float
            The prior log-density
        model_output : numpy.ndarray
            The model output
        likelihood : float
            The log-likelihood of the data, given the parameters.
        qoi : optional
            A Quantity of Interest. Default is None
        """

        # internalise parameters.
        self.parameters = parameters
        self.prior = prior
        self.model_output = model_output
        self.likelihood = likelihood
        self.qoi = qoi

        # compute the (unnormalised) posterior.
        self.posterior = self.prior + self.likelihood


class FailedLink(Link):

    """A FailedLink stands in for a sample whose model or likelihood
    evaluation failed (see tinyDA.ModelEvaluationError). It has no model
    output, and its log-likelihood and posterior are -inf, so it is never
    accepted when it is used as a proposal.

    Attributes
    ----------
    parameters : numpy.ndarray
        The parameters at which the evaluation failed.
    prior : float
        The prior log-density.
    model_output : None
        There is no model output.
    likelihood : float
        Always -inf.
    qoi : None
        There is no Quantity of Interest.
    posterior : float
        Always -inf.
    failed : bool
        Always True.
    error : str
        A description of the failure.
    reason : str or None
        A short code for the kind of failure, see
        tinyDA.ModelEvaluationError.
    """

    failed = True

    def __init__(self, parameters, prior=-np.inf, error="", reason=None):
        """
        Parameters
        ----------
        parameters : numpy.ndarray
            The parameters at which the evaluation failed.
        prior : float, optional
            The prior log-density. Default is -inf.
        error : str, optional
            A description of the failure. Default is an empty string.
        reason : str or None, optional
            A short code for the kind of failure. Default is None.
        """

        super().__init__(parameters, prior, None, -np.inf, None)

        # the posterior is -inf, whatever the prior is.
        self.posterior = -np.inf

        self.error = error
        self.reason = reason

    @classmethod
    def from_error(cls, error, prior=-np.inf):
        """Creates a FailedLink from a tinyDA.ModelEvaluationError.

        Parameters
        ----------
        error : tinyDA.ModelEvaluationError
            The error raised by the failed evaluation.
        prior : float, optional
            The prior log-density. Default is -inf.

        Returns
        ----------
        tinyDA.FailedLink
            A FailedLink at the parameters of the error.
        """

        return cls(error.parameters, prior, str(error), error.reason)
