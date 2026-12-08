"""Tests that a chain whose iteration does not finish is rolled back to its
last complete iteration, so that it can continue exactly as if the
unfinished iteration had never started."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import tinyDA as tda
from tinyDA.chain import Chain, DAChain, MLDAChain
from tinyDA.posterior import Posterior
from tinyDA.proposal import (
    GaussianRandomWalk,
    CrankNicolson,
    AdaptiveMetropolis,
    OperatorWeightedCrankNicolson,
    DREAMZ,
    MALA,
    KernelMALA,
)
from tinyDA.distributions import DefaultGaussianLogLike, AdaptiveGaussianLogLike
from tinyDA.exceptions import ModelEvaluationError, ConsecutiveFailuresError
from tinyDA.rng import spawn_chain_states

from failing_models import identity_model, FailingModel, every_nth_call
from chain_helpers import (
    DATA,
    PROPOSALS,
    build,
    base_models,
    levels,
    signature,
    _comparable,
    assert_same_state,
    assert_consistent,
    iterations_done,
)

# --------------------------------------------------------------------------------------------
# building chains


class InterruptingModel(FailingModel):
    """Raises KeyboardInterrupt (not a model failure) on the given calls."""

    def __call__(self, theta):
        self.calls += 1
        if self.calls in self.fail_on_calls:
            raise KeyboardInterrupt
        return self.base(theta)


# --------------------------------------------------------------------------------------------
# the main property: stop, roll back, continue == never stopped


def check_rollback_and_continue(kind, failing_level, fail_on_calls, iterations=40,
                                error=ModelEvaluationError, model_class=FailingModel,
                                proposal="grw", **options):
    _, states = spawn_chain_states(1234, 1)

    # an uninterrupted reference.
    reference = build(kind, base_models(kind), proposal, states[0], **options)
    reference.sample(iterations, progressbar=False)

    # the same chain, with a model that fails on the given calls.
    models = base_models(kind)
    faulty = model_class(models[failing_level], fail_on_calls)
    models[failing_level] = faulty
    chain = build(kind, models, proposal, states[0], on_model_failure="raise", **options)

    with pytest.raises(error):
        chain.sample(iterations, progressbar=False)

    done = iterations_done(chain)
    assert 0 <= done < iterations
    assert chain.failed
    assert_consistent(chain)

    # the state equals that of a twin which ran exactly `done` iterations.
    twin = build(kind, base_models(kind), proposal, states[0], **options)
    if done:
        twin.sample(done, progressbar=False)
    assert_same_state(chain, twin)

    # remove the fault and continue: the result equals the reference.
    faulty.fail_on_calls = set()
    chain.sample(iterations - done, progressbar=False)
    assert not chain.failed
    assert_consistent(chain)
    assert_same_state(chain, reference)


@pytest.mark.parametrize("call", [2, 9, 17])
@pytest.mark.parametrize("proposal", sorted(PROPOSALS))
def test_mh_rollback(proposal, call):
    check_rollback_and_continue("MH", 0, {call}, proposal=proposal)


@pytest.mark.parametrize("failing_level", [0, 1])
@pytest.mark.parametrize("call", [3, 11, 20])
@pytest.mark.parametrize("store_coarse_chain", [True, False])
@pytest.mark.parametrize("randomize", [False, True])
def test_da_rollback(failing_level, call, store_coarse_chain, randomize):
    if randomize and not store_coarse_chain:
        pytest.skip("randomized subchain lengths require the coarse chain")
    check_rollback_and_continue(
        "DA", failing_level, {call},
        store_coarse_chain=store_coarse_chain, randomize_subchain_length=randomize,
    )


@pytest.mark.parametrize("error_model", ["state-independent", "state-dependent"])
@pytest.mark.parametrize("failing_level", [0, 1])
def test_da_rollback_with_adaptive_error_model(error_model, failing_level):
    check_rollback_and_continue(
        "DA", failing_level, {14}, adaptive_error_model=error_model, subchain_length=1
    )


@pytest.mark.parametrize("failing_level", [0, 1, 2])
@pytest.mark.parametrize("call", [4, 13, 25])
@pytest.mark.parametrize("store_coarse_chain", [True, False])
@pytest.mark.parametrize("randomize", [False, True])
def test_mlda_rollback(failing_level, call, store_coarse_chain, randomize):
    if randomize and not store_coarse_chain:
        pytest.skip("randomized subchain lengths require the coarse chain")
    # finer levels are evaluated less often, so they fail on earlier calls.
    # call 1 is the initial evaluation, which is not part of sampling.
    call = max(2, call // (failing_level + 1))
    check_rollback_and_continue(
        "MLDA", failing_level, {call},
        store_coarse_chain=store_coarse_chain, randomize_subchain_length=randomize,
    )


@pytest.mark.parametrize("failing_level", [0, 1, 2])
def test_mlda_rollback_with_adaptive_error_model(failing_level):
    check_rollback_and_continue(
        "MLDA", failing_level, {15}, adaptive_error_model="state-independent"
    )


@pytest.mark.parametrize("kind, failing_level", [("MH", 0), ("DA", 0), ("DA", 1), ("MLDA", 0), ("MLDA", 2)])
def test_keyboard_interrupt_is_rolled_back(kind, failing_level):
    check_rollback_and_continue(
        kind, failing_level, {12}, error=KeyboardInterrupt, model_class=InterruptingModel
    )


@pytest.mark.parametrize("kind, n_levels", [("MH", 1), ("DA", 2), ("MLDA", 3)])
def test_consecutive_failures_are_rolled_back(kind, n_levels):
    """In reject mode, the iteration that hits max_consecutive_failures is
    rolled back, including its failure records."""
    _, states = spawn_chain_states(99, 1)
    models = base_models(kind)
    # five coarse failures in a row: finer evaluations come at most after
    # every third coarse evaluation, so three of them have no successful
    # evaluation in between.
    faulty = FailingModel(models[0], every_nth_call(1, start=10, stop=15))
    models[0] = faulty
    chain = build(kind, models, "grw", states[0])

    with pytest.raises(ConsecutiveFailuresError) as excinfo:
        chain.sample(40, progressbar=False)

    assert_consistent(chain)
    assert len(excinfo.value.failed_evaluations) == 3
    # the failures of the rolled-back iteration are not in the chain's record.
    done = iterations_done(chain)
    assert all(f["iteration"] <= done for f in chain.failed_evaluations)

    # continue without the fault.
    faulty.fail_on_calls = set()
    chain.sample(40 - done, progressbar=False)
    assert iterations_done(chain) == 40
    assert_consistent(chain)


# --------------------------------------------------------------------------------------------
# a fault in the middle of an adaptation step


def interrupting(proposal_class, at_t):
    """A subclass of the proposal that raises KeyboardInterrupt in adapt(),
    after the adaptation of step at_t has been done."""

    # kept outside the proposal, which the rollback restores.
    pending = [at_t]

    class Interrupting(proposal_class):
        def adapt(self, **kwargs):
            super().adapt(**kwargs)
            if pending and self.t == pending[0]:
                pending.clear()
                raise KeyboardInterrupt

    return Interrupting


ADAPTATION_CASES = [
    ("grw", GaussianRandomWalk, lambda cls: cls(C=0.1 * np.eye(2), adaptive=True, period=5)),
    ("am", AdaptiveMetropolis, lambda cls: cls(C0=0.1 * np.eye(2), t0=5, period=5, adaptive=True)),
    ("owpcn", OperatorWeightedCrankNicolson, lambda cls: cls(B=0.5 * np.eye(2), scaling=0.5, adaptive=True, period=5)),
    ("dreamz", DREAMZ, lambda cls: cls(M0=10, adaptive=True, period=5)),
    ("kmala", KernelMALA, lambda cls: cls(M=30, t0=10, scaling=0.2, period=5)),
]


@pytest.mark.parametrize("name, proposal_class, make", ADAPTATION_CASES)
@pytest.mark.parametrize("at_t", [10, 11])
def test_interrupted_adaptation_is_rolled_back(name, proposal_class, make, at_t):
    """t = 10 is an adaptation step (period 5, and t0 for KernelMALA and AM),
    t = 11 is not."""
    _, states = spawn_chain_states(7, 1)
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))

    def posterior():
        return Posterior(prior, DefaultGaussianLogLike(DATA, 0.05 * np.eye(2)), identity_model)

    chain = Chain(posterior(), make(interrupting(proposal_class, at_t)), np.zeros(2), rng_state=states[0])
    with pytest.raises(KeyboardInterrupt):
        chain.sample(30, progressbar=False)

    # MH adapts once per iteration, so the interrupted iteration is at_t.
    assert iterations_done(chain) == at_t - 1
    assert chain.proposal.t == at_t - 1

    twin = Chain(posterior(), make(proposal_class), np.zeros(2), rng_state=states[0])
    twin.sample(at_t - 1, progressbar=False)
    assert _comparable(chain.proposal.get_adaptive_state()) == _comparable(
        twin.proposal.get_adaptive_state()
    )

    # continue: equal to an uninterrupted run.
    chain.sample(30 - (at_t - 1), progressbar=False)
    reference = Chain(posterior(), make(proposal_class), np.zeros(2), rng_state=states[0])
    reference.sample(30, progressbar=False)
    assert_same_state(chain, reference)


def test_dreamz_in_place_arrays_are_restored():
    """DREAMZ changes LCR and DeltaCR in place, so they must be copied."""
    _, states = spawn_chain_states(8, 1)
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    posterior = Posterior(prior, DefaultGaussianLogLike(DATA, 0.05 * np.eye(2)), identity_model)
    chain = Chain(
        posterior, interrupting(DREAMZ, 10)(M0=10, adaptive=True, period=5),
        np.zeros(2), rng_state=states[0],
    )
    chain.sample(9, progressbar=False)
    before = (chain.proposal.LCR.copy(), chain.proposal.DeltaCR.copy())

    with pytest.raises(KeyboardInterrupt):
        chain.sample(5, progressbar=False)

    assert np.array_equal(chain.proposal.LCR, before[0])
    assert np.array_equal(chain.proposal.DeltaCR, before[1])


# --------------------------------------------------------------------------------------------
# misc


def test_rollback_without_own_stream_restores_global_generator():
    np.random.seed(3)
    chain = build("MH", [FailingModel(identity_model, {6})], on_model_failure="raise")
    chain.sample(3, progressbar=False)
    with pytest.raises(ModelEvaluationError):
        chain.sample(10, progressbar=False)
    after_rollback = np.random.get_state()[1].copy()

    np.random.seed(3)
    twin = build("MH", [identity_model])
    twin.sample(4, progressbar=False)
    assert np.array_equal(np.random.get_state()[1], after_rollback)


def test_failed_is_reset_by_a_successful_call():
    model = FailingModel(identity_model, {3})
    chain = build("MH", [model], on_model_failure="raise")
    with pytest.raises(ModelEvaluationError):
        chain.sample(10, progressbar=False)
    assert chain.failed

    chain.sample(5, progressbar=False)
    assert not chain.failed
    assert chain.failure is None


@pytest.mark.parametrize("name", sorted(PROPOSALS))
def test_get_adaptive_state_is_a_copy(name):
    chain = build("MH", [identity_model], name)
    chain.sample(12, progressbar=False)
    state = chain.proposal.get_adaptive_state()
    assert "scaling" in state and "t" in state
    if "C" in state and isinstance(state["C"], np.ndarray):
        state["C"][0, 0] = 1e9
        assert chain.proposal.C[0, 0] != 1e9


def test_get_adaptive_state_of_mlda():
    chain = build("MLDA", base_models("MLDA"), adaptive_error_model="state-independent")
    chain.sample(5, progressbar=False)
    state = chain.proposal.get_adaptive_state()
    assert set(state) == {"proposal", "bias"}
    # the coarsest MLDA level has no coarser level, and so no bias.
    assert set(state["proposal"]) == {"proposal"}
    assert "scaling" in state["proposal"]["proposal"]


@pytest.mark.ray
def test_get_adaptive_state_of_multiple_try():
    pytest.importorskip("ray")
    from tinyDA.ray import MultipleTry

    proposal = MultipleTry(GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True), 2)
    assert set(proposal.get_adaptive_state()) == {"kernel"}
