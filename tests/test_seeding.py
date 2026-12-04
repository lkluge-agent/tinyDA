import numpy as np
import pytest
from scipy.stats import multivariate_normal

import tinyDA as tda
from tinyDA.chain import Chain, DAChain
from tinyDA.posterior import Posterior
from tinyDA.proposal import GaussianRandomWalk, AdaptiveMetropolis, DREAMZ
from tinyDA.distributions import DefaultGaussianLogLike
from tinyDA.exceptions import ModelEvaluationError
from tinyDA.rng import spawn_chain_states, get_entropy, chain_rng

from failing_models import identity_model, FailingModel, RegionFailingModel

DATA = np.array([0.2, -0.3])


def make_posteriors(n_levels, model=identity_model):
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    return [
        Posterior(
            prior,
            DefaultGaussianLogLike(DATA, 0.05 * (n_levels - i) * np.eye(2)),
            model,
        )
        for i in range(n_levels)
    ]


def run(n_levels, seed, n_chains=2, iterations=30, force_sequential=True, **kwargs):
    posteriors = make_posteriors(n_levels, kwargs.pop("model", identity_model))
    proposal = kwargs.pop("proposal", GaussianRandomWalk(C=0.1 * np.eye(2)))
    return tda.sample(
        posteriors if n_levels > 1 else posteriors[0],
        proposal,
        iterations=iterations,
        n_chains=n_chains,
        subchain_length=kwargs.pop("subchain_length", 3),
        force_sequential=force_sequential,
        seed=seed,
        **kwargs,
    )


def sample_keys(out):
    return sorted(
        key
        for key in out
        if (key.startswith("chain") or key.startswith("promoted"))
        and out[key] is not None
    )


def chain_parameters(out, key):
    return np.array([link.parameters for link in out[key]])


def assert_same_samples(a, b, n_chains=None):
    keys = sample_keys(a)
    if n_chains is not None:
        keys = [k for k in keys if int(k.split("_")[-1]) < n_chains]
    assert keys
    for key in keys:
        assert np.array_equal(chain_parameters(a, key), chain_parameters(b, key)), key


LEVELS = [1, 2, 3]


# --------------------------------------------------------------------------------------------
# Seeds


def test_entropy_of_a_seed_reproduces_it():
    assert get_entropy(42) == 42
    entropy, states = spawn_chain_states(42, 3)
    entropy_again, states_again = spawn_chain_states(entropy, 3)
    for a, b in zip(states, states_again):
        assert np.array_equal(a[1], b[1])


def test_chain_streams_are_different():
    entropy, states = spawn_chain_states(1, 3)
    assert not np.array_equal(states[0][1], states[1][1])
    assert not np.array_equal(states[1][1], states[2][1])


def test_spawned_streams_do_not_depend_on_number_of_chains():
    _, states_1 = spawn_chain_states(7, 1)
    _, states_4 = spawn_chain_states(7, 4)
    assert np.array_equal(states_1[0][1], states_4[0][1])


# --------------------------------------------------------------------------------------------
# tinyDA.sample()


@pytest.mark.parametrize("n_levels", LEVELS)
def test_same_seed_gives_same_samples(n_levels):
    assert_same_samples(run(n_levels, seed=3), run(n_levels, seed=3))


@pytest.mark.parametrize("n_levels", LEVELS)
def test_different_seeds_give_different_samples(n_levels):
    a = run(n_levels, seed=3)
    b = run(n_levels, seed=4)
    key = sample_keys(a)[0]
    assert not np.array_equal(chain_parameters(a, key), chain_parameters(b, key))


@pytest.mark.parametrize("n_levels", LEVELS)
def test_chains_within_a_run_differ(n_levels):
    out = run(n_levels, seed=3, initial_parameters=np.zeros(2))
    finest = [k for k in sample_keys(out) if k.endswith("_0")][0][:-2]
    assert not np.array_equal(
        chain_parameters(out, finest + "_0"), chain_parameters(out, finest + "_1")
    )


@pytest.mark.parametrize("n_levels", LEVELS)
def test_chain_does_not_depend_on_number_of_chains(n_levels):
    one = run(n_levels, seed=5, n_chains=1)
    three = run(n_levels, seed=5, n_chains=3)
    assert_same_samples(one, three, n_chains=1)


@pytest.mark.parametrize("n_levels", LEVELS)
def test_seed_is_returned_and_reproduces_the_run(n_levels):
    np.random.seed(8)
    first = run(n_levels, seed=None)
    again = run(n_levels, seed=first["seed"])
    assert_same_samples(first, again)


def test_global_seed_still_makes_runs_reproducible():
    np.random.seed(9)
    a = run(2, seed=None)
    np.random.seed(9)
    b = run(2, seed=None)
    assert a["seed"] == b["seed"]
    assert_same_samples(a, b)


def test_sample_with_seed_leaves_global_generator_unchanged():
    np.random.seed(10)
    before = np.random.get_state()[1].copy()
    run(3, seed=11, iterations=20)
    assert np.array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize("iterations", [5, 40])
def test_global_generator_use_does_not_depend_on_iterations(iterations):
    # without a seed, only the seed itself is drawn from the global
    # generator, however long the chains run.
    np.random.seed(12)
    run(2, seed=None, iterations=iterations)
    after = np.random.get_state()[1].copy()

    np.random.seed(12)
    run(2, seed=None, iterations=3)
    assert np.array_equal(np.random.get_state()[1], after)


@pytest.mark.parametrize("n_levels", [2, 3])
def test_randomized_subchain_length_is_reproducible(n_levels):
    a = run(n_levels, seed=13, randomize_subchain_length=True)
    b = run(n_levels, seed=13, randomize_subchain_length=True)
    assert_same_samples(a, b)


def test_adaptive_proposal_is_reproducible():
    proposal = AdaptiveMetropolis(C0=0.1 * np.eye(2), period=5, t0=5)
    a = run(1, seed=14, iterations=60, proposal=proposal)
    b = run(1, seed=14, iterations=60, proposal=proposal)
    assert_same_samples(a, b)


def test_failures_are_reproducible():
    model = RegionFailingModel(threshold=0.3)
    a = run(2, seed=15, model=model, max_consecutive_failures=None)
    b = run(2, seed=15, model=model, max_consecutive_failures=None)
    assert_same_samples(a, b)
    assert a["failed_evaluations"][0]
    for x, y in zip(a["failed_evaluations"][0], b["failed_evaluations"][0]):
        assert np.array_equal(x["parameters"], y["parameters"])


def test_dreamz_lhs_archive_is_reproducible():
    def archive(seed):
        np.random.seed(seed)
        proposal = DREAMZ(M0=20, Z_method="lhs")
        proposal.setup_proposal(posterior=make_posteriors(1)[0])
        return proposal.Z

    assert np.array_equal(archive(16), archive(16))
    assert not np.array_equal(archive(16), archive(17))


def test_poisson_point_shuffle_uses_numpy_generator():
    proposal = tda.PoissonPointProposal()
    points = [{"position": np.array([float(i)])} for i in range(10)]

    np.random.seed(18)
    a = proposal.shuffle(points)
    np.random.seed(18)
    b = proposal.shuffle(points)

    assert [p["position"][0] for p in a] == [p["position"][0] for p in b]
    assert sorted(p["position"][0] for p in a) == list(range(10))


# --------------------------------------------------------------------------------------------
# chain objects


def make_chain(rng_state=None, model=identity_model, **kwargs):
    posterior = make_posteriors(1, model)[0]
    return Chain(
        posterior,
        GaussianRandomWalk(C=0.1 * np.eye(2)),
        np.zeros(2),
        rng_state=rng_state,
        **kwargs,
    )


def test_chain_with_own_stream_leaves_global_generator_unchanged():
    _, states = spawn_chain_states(19, 1)
    np.random.seed(20)
    before = np.random.get_state()[1].copy()

    chain = make_chain(states[0])
    chain.sample(20, progressbar=False)

    assert np.array_equal(np.random.get_state()[1], before)


def test_interleaved_chains_keep_their_streams():
    _, states = spawn_chain_states(21, 2)

    reference = make_chain(states[0])
    reference.sample(20, progressbar=False)

    a = make_chain(states[0])
    b = make_chain(states[1])
    a.sample(10, progressbar=False)
    b.sample(10, progressbar=False)
    np.random.random(5)  # other use of the global generator in between
    a.sample(10, progressbar=False)

    for x, y in zip(reference.chain, a.chain):
        assert np.array_equal(x.parameters, y.parameters)


def test_chain_without_own_stream_uses_global_generator():
    np.random.seed(22)
    a = make_chain()
    a.sample(10, progressbar=False)

    np.random.seed(22)
    b = make_chain()
    b.sample(10, progressbar=False)

    assert a._rng_state is None
    for x, y in zip(a.chain, b.chain):
        assert np.array_equal(x.parameters, y.parameters)


def test_global_generator_is_restored_after_an_error():
    _, states = spawn_chain_states(23, 1)
    chain = make_chain(
        states[0], model=FailingModel(fail_on_calls={5}), on_model_failure="raise"
    )

    np.random.seed(24)
    before = np.random.get_state()[1].copy()
    with pytest.raises(ModelEvaluationError):
        chain.sample(20, progressbar=False)

    assert np.array_equal(np.random.get_state()[1], before)
    # the chain's stream has moved on.
    assert not np.array_equal(chain._rng_state[1], states[0][1])


def test_chain_rng_without_stream_is_a_no_op():
    class Plain:
        pass

    np.random.seed(25)
    with chain_rng(Plain()):
        x = np.random.random()
    np.random.seed(25)
    assert x == np.random.random()


# --------------------------------------------------------------------------------------------
# Ray


@pytest.mark.parametrize("n_levels", LEVELS)
def test_sequential_and_parallel_give_same_samples(n_levels):
    pytest.importorskip("ray")
    sequential = run(n_levels, seed=26, n_chains=3, force_sequential=True)
    parallel = run(n_levels, seed=26, n_chains=3, force_sequential=False)
    assert_same_samples(sequential, parallel)


def test_sequential_and_parallel_failures_match():
    pytest.importorskip("ray")
    model = RegionFailingModel(threshold=0.3)
    sequential = run(1, seed=27, model=model, max_consecutive_failures=None)
    parallel = run(
        1, seed=27, model=model, max_consecutive_failures=None, force_sequential=False
    )
    assert_same_samples(sequential, parallel)
    assert len(sequential["failed_evaluations"][1]) == len(
        parallel["failed_evaluations"][1]
    )


# --------------------------------------------------------------------------------------------
# scipy distributions keep using the global generator after pickling and
# copying, so that they follow the chain's stream

import copy
import pickle

from scipy.stats import norm


def global_generator():
    return np.random.mtrand._rand


@pytest.mark.parametrize("copier", [copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_copied_posterior_prior_uses_global_generator(copier):
    posterior = copier(make_posteriors(1)[0])
    assert posterior.prior.random_state is global_generator()


@pytest.mark.parametrize("copier", [copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_copied_joint_prior_uses_global_generator(copier):
    prior = tda.JointPrior([norm(0, 1), norm(1, 2)])
    posterior = copier(Posterior(prior, DefaultGaussianLogLike(DATA, np.eye(2)), identity_model))
    assert all(d.random_state is global_generator() for d in posterior.prior.distributions)


def test_prior_with_own_random_state_is_left_alone():
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2), seed=3)
    posterior = pickle.loads(
        pickle.dumps(Posterior(prior, DefaultGaussianLogLike(DATA, np.eye(2)), identity_model))
    )
    assert posterior.prior.random_state is not global_generator()


def test_copied_proposal_distribution_uses_global_generator():
    proposal = copy.deepcopy(tda.IndependenceSampler(multivariate_normal(np.zeros(2))))
    assert proposal.q.random_state is global_generator()


def test_independence_sampler_chains_differ():
    # sample() copies the proposal for each chain; the copies must not draw
    # the same numbers.
    out = run(1, seed=28, n_chains=2, initial_parameters=np.zeros(2),
              proposal=tda.IndependenceSampler(multivariate_normal(np.zeros(2))))
    assert not np.array_equal(chain_parameters(out, "chain_0"), chain_parameters(out, "chain_1"))


def test_parallel_chains_start_at_different_points():
    pytest.importorskip("ray")
    out = run(2, seed=29, n_chains=3, force_sequential=False)
    starts = [out["chain_fine_{}".format(i)][0].parameters for i in range(3)]
    assert not np.array_equal(starts[0], starts[1])
    assert not np.array_equal(starts[1], starts[2])
