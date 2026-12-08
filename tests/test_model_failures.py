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
    from tinyDA.exceptions import ConsecutiveFailuresError
    assert tda.ConsecutiveFailuresError is ConsecutiveFailuresError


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


# --------------------------------------------------------------------------------------------
# G. Rejecting failed evaluations during sampling

from tinyDA.chain import Chain, DAChain, MLDAChain
from tinyDA.proposal import GaussianRandomWalk, MALA
from tinyDA.exceptions import ConsecutiveFailuresError
from tinyDA.failures import FailureTracker

from failing_models import every_nth_call, RegionMinusInfLikelihood

DATA = np.array([0.2, -0.3])


def make_posterior(model, covariance=0.05, likelihood=None):
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    if likelihood is None:
        likelihood = DefaultGaussianLogLike(DATA, covariance=covariance * np.eye(2))
    return Posterior(prior, likelihood, model)


def make_proposal():
    return GaussianRandomWalk(C=np.eye(2) * 0.1)


def all_links(chain):
    """All links stored by a chain object, on every level."""
    if isinstance(chain, Chain):
        return list(chain.chain)
    if isinstance(chain, DAChain):
        return list(chain.chain_coarse) + list(chain.chain_fine) + list(
            chain.promoted_coarse
        )
    links = list(chain.chain)
    level = chain.proposal
    while level is not None and hasattr(level, "chain"):
        links += list(level.chain) + list(level.promoted)
        level = getattr(level, "proposal", None)
    return links


def assert_consistent(chain, iterations):
    if isinstance(chain, Chain):
        assert len(chain.chain) == len(chain.accepted) == iterations + 1
    elif isinstance(chain, DAChain):
        assert len(chain.chain_fine) == len(chain.accepted_fine) == iterations + 1
        assert len(chain.promoted_coarse) == iterations + 1
        assert len(chain.subchain_lengths) == iterations
        assert len(chain.accepted_coarse) == len(chain.is_coarse)
        if chain.store_coarse_chain:
            assert len(chain.chain_coarse) == len(chain.is_coarse)
    else:
        assert len(chain.chain) == len(chain.accepted) == iterations + 1
        level = chain.proposal
        while hasattr(level, "is_local"):
            assert len(level.chain) == len(level.accepted) == len(level.is_local)
            level = level.proposal


def build_chain(kind, models, **kwargs):
    """Builds an MH, DA or MLDA chain with one model per level, coarsest
    first."""
    posteriors = [make_posterior(m, covariance=0.05 * (len(models) - i)) for i, m in enumerate(models)]
    initial_parameters = kwargs.pop("initial_parameters", np.zeros(2))
    if kind == "MH":
        return Chain(posteriors[0], make_proposal(), initial_parameters, **kwargs)
    if kind == "DA":
        return DAChain(
            posteriors[0],
            posteriors[1],
            make_proposal(),
            kwargs.pop("subchain_length", 3),
            initial_parameters=initial_parameters,
            **kwargs,
        )
    return MLDAChain(
        posteriors,
        make_proposal(),
        kwargs.pop("subchain_lengths", [3, 2]),
        initial_parameters=initial_parameters,
        **kwargs,
    )


# which level fails, for each kind of chain; levels are counted from the
# coarsest (0).
FAILING_LEVEL_CASES = [
    ("MH", 1, 0),
    ("DA", 2, 0),
    ("DA", 2, 1),
    ("MLDA", 3, 0),
    ("MLDA", 3, 1),
    ("MLDA", 3, 2),
]


@pytest.mark.parametrize("kind, n_levels, failing_level", FAILING_LEVEL_CASES)
def test_failed_evaluations_are_rejected(kind, n_levels, failing_level):
    np.random.seed(1)
    iterations = 60

    # every third call of the failing level's model fails, so there are
    # never three failures in a row on that level.
    models = [identity_model for i in range(n_levels)]
    failing_model = FailingModel(fail_on_calls=every_nth_call(3))
    models[failing_level] = failing_model

    chain = build_chain(kind, models)
    chain.sample(iterations, progressbar=False)

    assert_consistent(chain, iterations)

    # no failed link ever enters a chain.
    assert not any(link.failed for link in all_links(chain))

    # the failures are recorded, on the failing level only.
    failures = chain.failed_evaluations
    assert len(failures) > 0
    assert len(failures) == len(failing_model.fail_on_calls & set(range(1, failing_model.calls + 1)))
    assert {f["level"] for f in failures} == {failing_level}
    for f in failures:
        assert f["reason"] == "model_exception"
        assert "simulated model crash" in f["error"]
        assert f["parameters"] is not None
        assert 1 <= f["iteration"] <= iterations
        assert f["runtime"] >= 0


@pytest.mark.parametrize("model_class", [NoneModel, NaNModel])
def test_none_and_nan_outputs_are_rejected(model_class):
    np.random.seed(2)
    model = model_class(fail_on_calls=every_nth_call(4))
    chain = build_chain("MH", [model])
    chain.sample(40, progressbar=False)

    assert_consistent(chain, 40)
    assert not any(link.failed for link in chain.chain)
    expected_reason = "no_output" if model_class is NoneModel else "nan_likelihood"
    assert {f["reason"] for f in chain.failed_evaluations} == {expected_reason}


@pytest.mark.parametrize("kind, n_levels", [("MH", 1), ("DA", 2), ("MLDA", 3)])
def test_failure_region_matches_minus_inf_likelihood(kind, n_levels):
    """Rejecting failures in a region gives exactly the same chain as a
    likelihood that is -inf in that region, with the same seed. This also
    checks that failures do not change the random number stream."""

    def run(failing):
        np.random.seed(3)
        posteriors = []
        for i in range(n_levels):
            covariance = 0.05 * (n_levels - i) * np.eye(2)
            base = DefaultGaussianLogLike(np.array([0.9, 0.0]), covariance)
            if failing:
                posteriors.append(
                    make_posterior(RegionFailingModel(threshold=1.0), likelihood=base)
                )
            else:
                posteriors.append(
                    make_posterior(
                        identity_model,
                        likelihood=RegionMinusInfLikelihood(base, threshold=1.0),
                    )
                )
        kwargs = {"max_consecutive_failures": None}
        if kind == "MH":
            chain = Chain(posteriors[0], make_proposal(), np.zeros(2), **kwargs)
        elif kind == "DA":
            chain = DAChain(posteriors[0], posteriors[1], make_proposal(), 3, initial_parameters=np.zeros(2), **kwargs)
        else:
            chain = MLDAChain(posteriors, make_proposal(), [3, 2], initial_parameters=np.zeros(2), **kwargs)
        chain.sample(150, progressbar=False)
        return chain, np.random.get_state()[1].copy()

    reference, reference_rng = run(failing=False)
    failing, failing_rng = run(failing=True)

    assert len(reference.failed_evaluations) == 0
    assert len(failing.failed_evaluations) > 0

    reference_links = all_links(reference)
    failing_links = all_links(failing)
    assert len(reference_links) == len(failing_links)
    for a, b in zip(reference_links, failing_links):
        assert np.array_equal(a.parameters, b.parameters)

    # no sample from the failing region.
    assert all(link.parameters[0] <= 1.0 for link in failing_links)

    # both runs used the random number stream in the same way.
    assert np.array_equal(reference_rng, failing_rng)


def test_failures_independent_of_parameters_keep_the_posterior():
    np.random.seed(4)
    model = FailingModel(fail_on_calls=every_nth_call(5))
    chain = build_chain("MH", [model])
    chain.sample(6000, progressbar=False)

    samples = np.array([link.parameters for link in chain.chain[1000:]])
    # prior N(0, I), likelihood N(DATA, 0.05 I), identity model.
    posterior_mean = DATA / 0.05 / (1 + 1 / 0.05)
    posterior_std = np.sqrt(1 / (1 + 1 / 0.05))

    assert np.allclose(samples.mean(axis=0), posterior_mean, atol=0.05)
    assert np.allclose(samples.std(axis=0), posterior_std, rtol=0.2)
    assert len(chain.failed_evaluations) > 1000


# ----- consecutive failures


def test_two_failures_in_a_row_are_tolerated():
    np.random.seed(5)
    # calls 2 and 3 fail (iterations 1 and 2), call 4 works.
    chain = build_chain("MH", [FailingModel(fail_on_calls={2, 3})])
    chain.sample(10, progressbar=False)

    assert_consistent(chain, 10)
    assert len(chain.failed_evaluations) == 2
    assert chain.failures.consecutive_failures == 0


def test_three_failures_in_a_row_stop_the_chain():
    np.random.seed(6)
    chain = build_chain("MH", [FailingModel(fail_on_calls={5, 6, 7})])

    with pytest.raises(ConsecutiveFailuresError) as excinfo:
        chain.sample(20, progressbar=False)

    assert excinfo.value.n_failures == 3
    assert isinstance(excinfo.value, ModelEvaluationError)
    assert isinstance(excinfo.value.__cause__, ModelEvaluationError)
    # the error keeps the records of the three failures in a row.
    assert [f["iteration"] for f in excinfo.value.failed_evaluations] == [4, 5, 6]
    # the chain was rolled back to the end of iteration 5, before the third
    # failure, so only the first two are recorded in the chain.
    assert len(chain.chain) == 6
    assert [f["iteration"] for f in chain.failed_evaluations] == [4, 5]
    assert chain.failed and chain.failure is excinfo.value


def test_ordinary_rejections_do_not_count():
    np.random.seed(7)
    # a tiny likelihood variance makes almost every proposal a rejection.
    posterior = make_posterior(identity_model, covariance=1e-6)
    chain = Chain(posterior, make_proposal(), DATA.copy())
    chain.sample(100, progressbar=False)

    assert np.mean(chain.accepted[1:]) < 0.1
    assert len(chain.failed_evaluations) == 0
    assert chain.failures.consecutive_failures == 0


def test_failures_on_different_levels_add_up():
    np.random.seed(8)
    # a flat likelihood and a tiny step size make every coarse proposal
    # accepted, so each iteration evaluates the coarse model once
    # (subchain length 1) and then the fine model once.
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    coarse_model = FailingModel(fail_on_calls=every_nth_call(1, start=3))
    fine_model = FailingModel(fail_on_calls=every_nth_call(1, start=2))
    coarse = Posterior(prior, ConstantLikelihood(0.0), coarse_model)
    fine = Posterior(prior, ConstantLikelihood(0.0), fine_model)
    proposal = GaussianRandomWalk(C=np.eye(2) * 1e-12)
    chain = DAChain(
        coarse, fine, proposal, 1, initial_parameters=np.zeros(2),
        max_consecutive_failures=2,
    )

    # iteration 1: coarse call 2 works, fine call 2 fails (1 in a row).
    # iteration 2: coarse call 3 fails (2 in a row), so the chain stops.
    with pytest.raises(ConsecutiveFailuresError) as excinfo:
        chain.sample(50, progressbar=False)

    streak = excinfo.value.failed_evaluations
    assert [f["level"] for f in streak] == [1, 0]
    assert [f["iteration"] for f in streak] == [1, 2]

    # rolled back to the end of iteration 1.
    assert [f["level"] for f in chain.failed_evaluations] == [1]
    assert chain.failures.consecutive_failures == 1


def test_max_consecutive_failures_none_disables_the_limit():
    np.random.seed(9)
    model = FailingModel(fail_on_calls=every_nth_call(1, start=2, stop=30))
    chain = build_chain("MH", [model], max_consecutive_failures=None)
    chain.sample(40, progressbar=False)

    assert_consistent(chain, 40)
    assert len(chain.failed_evaluations) == 28


def test_consecutive_failures_across_mlda_levels_stop_the_chain():
    np.random.seed(10)
    models = [FailingModel(fail_on_calls=every_nth_call(1, start=2)) for i in range(3)]
    chain = build_chain("MLDA", models)

    with pytest.raises(ConsecutiveFailuresError) as excinfo:
        chain.sample(20, progressbar=False)

    # the coarsest level fails first, three times in a row, in the first
    # iteration, which is rolled back.
    assert [f["level"] for f in excinfo.value.failed_evaluations] == [0, 0, 0]
    assert chain.failed_evaluations == []
    assert len(chain.chain) == 1


# ----- raise mode


@pytest.mark.parametrize("kind, n_levels", [("MH", 1), ("DA", 2), ("MLDA", 3)])
def test_raise_mode_raises(kind, n_levels):
    np.random.seed(11)
    models = [FailingModel(fail_on_calls={3}) for i in range(n_levels)]
    chain = build_chain(kind, models, on_model_failure="raise")

    with pytest.raises(ModelEvaluationError) as excinfo:
        chain.sample(20, progressbar=False)

    assert not isinstance(excinfo.value, ConsecutiveFailuresError)
    assert len(chain.failed_evaluations) == 0


def test_invalid_failure_options():
    with pytest.raises(ValueError):
        FailureTracker(on_model_failure="ignore")
    with pytest.raises(ValueError):
        FailureTracker(max_consecutive_failures=0)


# ----- initial point


@pytest.mark.parametrize("kind, n_levels", [("MH", 1), ("DA", 2), ("MLDA", 3)])
def test_failed_initial_draw_is_redrawn(kind, n_levels):
    np.random.seed(12)
    # the finest model fails on its first two calls, i.e. at the first two
    # initial points drawn from the prior.
    models = [identity_model for i in range(n_levels)]
    models[-1] = FailingModel(fail_on_calls={1, 2})
    chain = build_chain(kind, models, initial_parameters=None)

    initial_failures = [f for f in chain.failed_evaluations if f["iteration"] == 0]
    assert len(initial_failures) == 2
    assert not np.array_equal(initial_failures[0]["parameters"], chain.initial_parameters)

    chain.sample(10, progressbar=False)
    assert_consistent(chain, 10)


def test_failed_initial_parameters_from_user_raise():
    chain_args = dict(initial_parameters=np.array([0.5, 0.5]))
    with pytest.raises(ModelEvaluationError, match="initial parameters"):
        build_chain("MH", [FailingModel(fail_on_calls={1})], **chain_args)


def test_too_many_failed_initial_draws_raise():
    np.random.seed(13)
    model = FailingModel(fail_on_calls=every_nth_call(1, start=1))
    with pytest.raises(ModelEvaluationError, match="4 initial parameters"):
        build_chain("MH", [model], initial_parameters=None, max_initial_draws=4)
    assert model.calls == 4


def test_raise_mode_does_not_redraw_initial_point():
    np.random.seed(14)
    model = FailingModel(fail_on_calls={1})
    with pytest.raises(ModelEvaluationError):
        build_chain("MH", [model], initial_parameters=None, on_model_failure="raise")
    assert model.calls == 1


# ----- proposals that evaluate the model themselves


def test_mala_gradient_failure_is_rejected():
    np.random.seed(15)
    # MALA approximates the gradient with finite differences, which
    # evaluates the model. Every 7th call fails, including some of those.
    model = FailingModel(fail_on_calls=every_nth_call(7))
    posterior = make_posterior(model)
    chain = Chain(posterior, MALA(scaling=0.1), np.zeros(2))
    chain.sample(30, progressbar=False)

    assert_consistent(chain, 30)
    assert not any(link.failed for link in chain.chain)
    assert len(chain.failed_evaluations) > 0


@pytest.mark.parametrize("error_model", ["state-independent", "state-dependent"])
def test_failures_with_adaptive_error_model(error_model):
    np.random.seed(16)
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    coarse = Posterior(
        prior,
        AdaptiveGaussianLogLike(DATA, 0.1 * np.eye(2)),
        FailingModel(lambda theta: 0.9 * np.array(theta), every_nth_call(4)),
    )
    fine = Posterior(
        prior,
        AdaptiveGaussianLogLike(DATA, 0.05 * np.eye(2)),
        FailingModel(fail_on_calls=every_nth_call(3)),
    )
    chain = DAChain(
        coarse,
        fine,
        make_proposal(),
        1,
        initial_parameters=np.zeros(2),
        adaptive_error_model=error_model,
    )
    chain.sample(50, progressbar=False)

    assert_consistent(chain, 50)
    assert {f["level"] for f in chain.failed_evaluations} == {0, 1}
    assert np.all(np.isfinite(chain.bias.get_sigma()))


# ----- tinyDA.sample()


@pytest.mark.parametrize("n_levels", [1, 2, 3])
def test_sample_records_failed_evaluations(n_levels):
    np.random.seed(17)
    posteriors = [
        make_posterior(FailingModel(fail_on_calls=every_nth_call(5)))
        for i in range(n_levels)
    ]
    out = tda.sample(
        posteriors if n_levels > 1 else posteriors[0],
        make_proposal(),
        iterations=30,
        n_chains=2,
        subchain_length=2,
        force_sequential=True,
        # failures on different levels can line up, so the limit is off.
        max_consecutive_failures=None,
    )

    assert set(out["failed_evaluations"].keys()) == {0, 1}
    assert sum(len(f) for f in out["failed_evaluations"].values()) > 0


def test_sample_without_failures_has_empty_records():
    np.random.seed(18)
    out = tda.sample(
        make_posterior(identity_model), make_proposal(), iterations=10, n_chains=2,
        force_sequential=True,
    )
    assert out["failed_evaluations"] == {0: [], 1: []}


def test_sample_raise_mode():
    """sample() saves the state, then raises SamplingInterrupted, with the
    ModelEvaluationError as its cause (see also tests/test_resume.py)."""
    np.random.seed(19)
    with pytest.raises(tda.SamplingInterrupted) as excinfo:
        tda.sample(
            make_posterior(FailingModel(fail_on_calls={5})),
            make_proposal(),
            iterations=10,
            on_model_failure="raise",
        )
    assert isinstance(excinfo.value.__cause__, ModelEvaluationError)


def test_sample_rejects_invalid_options():
    with pytest.raises(ValueError):
        tda.sample(make_posterior(identity_model), make_proposal(), 10, on_model_failure="skip")
    with pytest.raises(ValueError):
        tda.sample(make_posterior(identity_model), make_proposal(), 10, max_consecutive_failures=0)


def test_sample_redraws_failed_initial_points():
    np.random.seed(20)
    model = FailingModel(fail_on_calls={1})
    out = tda.sample(make_posterior(model), make_proposal(), iterations=10)

    assert out["failed_evaluations"][0][0]["iteration"] == 0
    assert len(out["chain_0"]) == 11


# ----- Ray


@pytest.mark.ray
def test_multiple_try_candidate_failures():
    pytest.importorskip("ray")
    from tinyDA.ray import MultipleTry

    np.random.seed(21)
    model = RegionFailingModel(threshold=0.5)
    posterior = make_posterior(model, likelihood=DefaultGaussianLogLike(np.array([0.6, 0.0]), 0.05 * np.eye(2)))
    chain = Chain(posterior, MultipleTry(make_proposal(), 4), np.zeros(2), max_consecutive_failures=None)
    chain.sample(20, progressbar=False)

    assert_consistent(chain, 20)
    assert not any(link.failed for link in chain.chain)
    assert all(link.parameters[0] <= 0.5 for link in chain.chain)


@pytest.mark.ray
def test_parallel_sampling_records_failed_evaluations():
    pytest.importorskip("ray")
    np.random.seed(22)
    out = tda.sample(
        make_posterior(FailingModel(fail_on_calls=every_nth_call(5))),
        make_proposal(),
        iterations=20,
        n_chains=2,
    )
    assert set(out["failed_evaluations"].keys()) == {0, 1}
    assert all(len(f) > 0 for f in out["failed_evaluations"].values())
