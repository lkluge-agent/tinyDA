"""Tests for the covariance adaptation of tinyDA.AdaptiveMetropolis: the
sample moments are estimated only from the samples from iteration t0 on."""

import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import tinyDA as tda

D = 3
STD = np.array([0.3, 0.03, 0.1])


def posterior():
    prior = multivariate_normal(np.zeros(D), 100 * np.eye(D))
    likelihood = tda.GaussianLogLike(np.zeros(D), np.diag(STD**2))
    return tda.Posterior(prior, likelihood, lambda theta: theta)


def run(proposal, iterations, initial=None, seed=0):
    np.random.seed(seed)
    initial = np.zeros(D) if initial is None else initial
    chain = tda.Chain(posterior(), proposal, initial)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chain.sample(iterations, progressbar=False)
    return chain


def samples(chain, start, stop):
    """The parameters after iterations start .. stop (chain[i] is the
    sample after iteration i)."""
    return np.array([link.parameters for link in chain.chain[start:stop + 1]])


def haario(x, sd, epsilon):
    """The AM covariance of samples x (Haario et al., 2001)."""
    return sd * np.cov(x.T, ddof=1) + sd * epsilon * np.eye(D)


@pytest.mark.parametrize("t0", [0, 7, 50])
def test_moments_are_estimated_from_t0_on(t0):
    proposal = tda.AdaptiveMetropolis(C0=0.01 * np.eye(D), t0=t0, period=10)
    t = t0 + 35
    chain = run(proposal, t)
    x = samples(chain, t0, t)

    moments = chain.proposal.AM_recursor
    assert moments.t == len(x)
    assert np.allclose(moments.mu, x.mean(axis=0))
    assert np.allclose(moments.sigma, haario(x, proposal.sd, proposal.epsilon))


def test_samples_before_t0_are_not_used():
    proposal = tda.AdaptiveMetropolis(C0=0.01 * np.eye(D), t0=20, period=10)
    chain = run(proposal, 19)
    assert chain.proposal.AM_recursor is None
    assert chain.proposal.get_adaptive_state()["t"] == 19
    assert "AM_recursor" not in chain.proposal.get_adaptive_state()


@pytest.mark.parametrize("t0", [0, 20])
def test_covariance_is_replaced_every_period_after_t0(t0):
    C0 = 0.01 * np.eye(D)
    proposal = tda.AdaptiveMetropolis(C0=C0, t0=t0, period=10)
    chain = run(proposal, t0 + 9)
    assert chain.proposal.C is C0

    # after period iterations from t0, C is the estimate of the samples
    # since t0, and it stays until the next period.
    for t in (t0 + 10, t0 + 20):
        chain.sample(t - len(chain.chain) + 1, progressbar=False)
        expected = haario(samples(chain, t0, t), proposal.sd, proposal.epsilon)
        assert np.allclose(chain.proposal.C, expected)
        chain.sample(5, progressbar=False)
        assert np.allclose(chain.proposal.C, expected)


def test_t0_zero_includes_the_initial_sample():
    """t0 = 0 keeps the previous behaviour: the initial sample is the first
    sample of the estimate."""
    proposal = tda.AdaptiveMetropolis(C0=0.01 * np.eye(D), period=10)
    chain = run(proposal, 10)
    x = samples(chain, 0, 10)
    assert chain.proposal.AM_recursor.t == 11
    assert np.allclose(chain.proposal.C, haario(x, proposal.sd, proposal.epsilon))


def test_burn_in_does_not_spoil_the_covariance():
    """A chain that starts far from the posterior: with the estimate
    starting after the burn-in, the proposal fits the posterior; with the
    burn-in in the estimate, the proposal is far too wide."""
    start = np.full(D, 3.0)

    def fitted(t0):
        proposal = tda.AdaptiveMetropolis(C0=np.diag(STD**2), t0=t0, period=100)
        chain = run(proposal, 6000, initial=start, seed=3)
        widest = np.sqrt(np.linalg.eigvalsh(chain.proposal.C).max())
        return widest / STD.max(), np.mean(chain.accepted[-2000:])

    width_from_start, acceptance_from_start = fitted(0)
    width_after_burn_in, acceptance_after_burn_in = fitted(2000)

    # the optimal AM proposal has standard deviations of about
    # sqrt(sd) * STD, i.e. 1.4 * STD in 3 dimensions.
    assert width_after_burn_in < 2.5
    assert acceptance_after_burn_in > 0.15
    assert width_from_start > 3 * width_after_burn_in
    assert acceptance_from_start < acceptance_after_burn_in / 2


def test_rollback_before_and_at_t0(tmp_path):
    """A failure at the iteration where the estimate starts rolls the
    estimate back as well, and resuming gives the same chain."""
    from failing_models import FailingModel

    def sample_with(model):
        prior = multivariate_normal(np.zeros(D), 100 * np.eye(D))
        likelihood = tda.GaussianLogLike(np.zeros(D), np.diag(STD**2))
        return tda.sample(
            tda.Posterior(prior, likelihood, model),
            tda.AdaptiveMetropolis(C0=0.01 * np.eye(D), t0=10, period=5),
            30,
            initial_parameters=np.zeros(D),
            seed=5,
            on_model_failure="checkpoint",
            checkpoint_path=tmp_path / "checkpoint.pkl",
        )

    identity = lambda theta: theta
    reference = sample_with(identity)
    # call 11 is the evaluation of iteration 10 (call 1 is the initial point).
    with pytest.warns(UserWarning, match="Sampling stopped"):
        sample_with(FailingModel(identity, {11}))
    saved = tda.load_checkpoint(tmp_path / "checkpoint.pkl")
    assert saved["chains"][0].proposal.AM_recursor is None

    resumed = tda.resume(tmp_path / "checkpoint.pkl", posteriors=None)
    assert [l.parameters.tolist() for l in resumed["chain_0"]] == [
        l.parameters.tolist() for l in reference["chain_0"]
    ]
