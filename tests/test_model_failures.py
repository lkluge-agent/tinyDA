import pickle

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import tinyDA as tda
from tinyDA.posterior import Posterior
from tinyDA.link import Link, FailedLink
from tinyDA.exceptions import ModelEvaluationError, SamplingInterrupted
from tinyDA.distributions import DefaultGaussianLogLike, AdaptiveGaussianLogLike

from failing_models import (
    identity_model,
    FailingModel,
    NoneModel,
    NaNModel,
    RegionFailingModel,
    RaisingLikelihood,
    ConstantLikelihood,
)


# --------------------------------------------------------------------------------------------
# Fixtures


@pytest.fixture
def prior():
    return multivariate_normal(mean=np.zeros(2), cov=np.eye(2))


@pytest.fixture
def likelihood():
    return DefaultGaussianLogLike(np.array([0.2, -0.3]), covariance=0.05 * np.eye(2))


@pytest.fixture
def parameters():
    return np.array([0.1, 0.2])


# --------------------------------------------------------------------------------------------
# Successful evaluations are unchanged


def test_create_link_unchanged_for_working_model(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, identity_model)
    link = posterior.create_link(parameters)

    assert type(link) is Link
    assert link.failed is False
    assert np.allclose(link.model_output, parameters)
    assert link.prior == pytest.approx(prior.logpdf(parameters))
    assert link.likelihood == pytest.approx(likelihood.loglike(parameters))
    assert link.posterior == pytest.approx(link.prior + link.likelihood)


def test_minus_inf_likelihood_is_not_a_failure(prior, parameters):
    posterior = Posterior(prior, ConstantLikelihood(-np.inf), identity_model)
    link = posterior.create_link(parameters)

    assert link.failed is False
    assert link.likelihood == -np.inf
    assert link.posterior == -np.inf


# --------------------------------------------------------------------------------------------
# Model failures


def test_model_exception_is_wrapped(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, FailingModel(fail_on_calls={1}))

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    error = excinfo.value
    assert isinstance(error, RuntimeError)
    assert error.reason == "model_exception"
    assert error.parameters is parameters
    assert isinstance(error.__cause__, RuntimeError)
    assert "simulated model crash" in str(error)


def test_model_failure_is_not_sticky(prior, likelihood, parameters):
    # only the first call fails; the next evaluation works again.
    model = FailingModel(fail_on_calls={1})
    posterior = Posterior(prior, likelihood, model)

    with pytest.raises(ModelEvaluationError):
        posterior.create_link(parameters)

    link = posterior.create_link(parameters)
    assert link.failed is False
    assert model.calls == 2


@pytest.mark.parametrize("return_tuple", [False, True])
def test_model_returning_none_is_a_failure(prior, likelihood, parameters, return_tuple):
    if return_tuple:
        model = lambda theta: (None, "qoi")
    else:
        model = NoneModel(fail_on_calls={1})
    posterior = Posterior(prior, likelihood, model)

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    assert excinfo.value.reason == "no_output"
    assert excinfo.value.parameters is parameters


def test_model_output_of_wrong_type_is_still_a_type_error(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, lambda theta: list(theta))

    with pytest.raises(TypeError, match="numpy array"):
        posterior.create_link(parameters)


def test_keyboard_interrupt_is_not_wrapped(prior, likelihood, parameters):
    def interrupted_model(theta):
        raise KeyboardInterrupt

    posterior = Posterior(prior, likelihood, interrupted_model)

    with pytest.raises(KeyboardInterrupt):
        posterior.create_link(parameters)


def test_logpdf_raises_on_failure(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, FailingModel(fail_on_calls={1}))

    with pytest.raises(ModelEvaluationError):
        posterior.logpdf(parameters)


# --------------------------------------------------------------------------------------------
# Likelihood failures


def test_likelihood_exception_is_wrapped(prior, parameters):
    posterior = Posterior(prior, RaisingLikelihood(), identity_model)

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    assert excinfo.value.reason == "likelihood_exception"
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_nan_likelihood_is_a_failure(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, NaNModel(fail_on_calls={1}))

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    assert excinfo.value.reason == "nan_likelihood"


def test_update_link_wraps_likelihood_exception(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, identity_model)
    link = posterior.create_link(parameters)

    posterior.likelihood = RaisingLikelihood()
    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.update_link(link)

    assert excinfo.value.reason == "likelihood_exception"


def test_update_link_with_nan_likelihood_is_a_failure(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, identity_model)
    link = posterior.create_link(parameters)

    posterior.likelihood = ConstantLikelihood(np.nan)
    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.update_link(link)

    assert excinfo.value.reason == "nan_likelihood"


def test_update_link_wraps_custom_bias_failure(prior, parameters):
    class FailingBiasLikelihood(AdaptiveGaussianLogLike):
        def loglike_custom_bias(self, x, bias):
            raise ValueError("simulated custom-bias failure")

    likelihood = FailingBiasLikelihood(np.array([0.2, -0.3]), 0.05 * np.eye(2))
    posterior = Posterior(prior, likelihood, identity_model)
    link = posterior.create_link(parameters)

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.update_link(link, bias=np.zeros(2))

    assert excinfo.value.reason == "likelihood_exception"


def test_update_link_with_bias_unchanged_for_working_likelihood(prior, parameters):
    likelihood = AdaptiveGaussianLogLike(np.array([0.2, -0.3]), 0.05 * np.eye(2))
    posterior = Posterior(prior, likelihood, identity_model)
    link = posterior.create_link(parameters)

    bias = np.array([0.01, -0.02])
    updated = posterior.update_link(link, bias=bias)

    assert updated.likelihood == pytest.approx(
        likelihood.loglike_custom_bias(link.model_output, bias)
    )


# --------------------------------------------------------------------------------------------
# FailedLink


def test_failed_link_attributes(parameters):
    link = FailedLink(parameters, prior=-1.5, error="boom", reason="model_exception")

    assert isinstance(link, Link)
    assert link.failed is True
    assert link.parameters is parameters
    assert link.prior == -1.5
    assert link.model_output is None
    assert link.qoi is None
    assert link.likelihood == -np.inf
    assert link.posterior == -np.inf
    assert link.error == "boom"
    assert link.reason == "model_exception"


def test_failed_link_from_error(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, FailingModel(fail_on_calls={1}))

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    link = FailedLink.from_error(excinfo.value, prior=prior.logpdf(parameters))

    assert link.failed is True
    assert link.parameters is parameters
    assert link.posterior == -np.inf
    assert link.reason == "model_exception"
    assert "simulated model crash" in link.error


def test_update_link_returns_failed_link_unchanged(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, identity_model)
    link = FailedLink(parameters)

    assert posterior.update_link(link) is link


# --------------------------------------------------------------------------------------------
# Exceptions


def test_model_evaluation_error_pickles(prior, likelihood, parameters):
    posterior = Posterior(prior, likelihood, FailingModel(fail_on_calls={1}))

    with pytest.raises(ModelEvaluationError) as excinfo:
        posterior.create_link(parameters)

    restored = pickle.loads(pickle.dumps(excinfo.value))

    assert type(restored) is ModelEvaluationError
    assert str(restored) == str(excinfo.value)
    assert np.array_equal(restored.parameters, parameters)
    assert restored.reason == "model_exception"
    assert isinstance(restored.__cause__, RuntimeError)


def test_sampling_interrupted_pickles():
    error = SamplingInterrupted("stopped", "checkpoint.pkl", {"n_chains": 1})
    restored = pickle.loads(pickle.dumps(error))

    assert str(restored) == "stopped"
    assert restored.checkpoint_path == "checkpoint.pkl"
    assert restored.result == {"n_chains": 1}


def test_exceptions_are_exported():
    assert tda.ModelEvaluationError is ModelEvaluationError
    assert tda.SamplingInterrupted is SamplingInterrupted
    assert tda.FailedLink is FailedLink


# --------------------------------------------------------------------------------------------
# get_MAP and get_ML treat failed evaluations as extremely unlikely


@pytest.mark.parametrize("estimator", [tda.get_MAP, tda.get_ML])
def test_optimisers_skip_failed_evaluations(prior, estimator):
    # the unconstrained optimum has theta[0] > 1, where the model fails, so
    # the optimiser has to run into failed evaluations.
    likelihood = DefaultGaussianLogLike(np.array([1.5, 0.0]), 0.05 * np.eye(2))
    model = RegionFailingModel(threshold=1.0)
    posterior = Posterior(prior, likelihood, model)

    with pytest.raises(ModelEvaluationError):
        posterior.create_link(np.array([1.5, 0.0]))

    estimate = estimator(
        posterior, initial_parameters=np.zeros(2), method="Nelder-Mead"
    )

    assert np.all(np.isfinite(estimate))
    assert estimate[0] <= 1.0
    assert estimate[0] == pytest.approx(1.0, abs=0.05)
