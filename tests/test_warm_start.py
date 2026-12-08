"""Tests for tinyDA.proposal_from_checkpoint(): starting a new run with the
adapted proposal of a checkpoint (test 55 of the plan in
misc/graceful_exit_plan.md)."""

import numpy as np
import pytest

import tinyDA as tda

from failing_models import FailingModel
from chain_helpers import PROPOSALS, _comparable, base_models
from test_resume import posteriors_for, run

ITERATIONS = 60


def stopped_run(tmp_path, kind="MH", proposal="grw", fail_on=40, **options):
    """A run that stopped after adapting for a while, and its checkpoint."""
    path = tmp_path / "checkpoint.pkl"
    models = base_models(kind)
    models[0] = FailingModel(models[0], {fail_on})
    with pytest.warns(UserWarning, match="Sampling stopped"):
        run(kind, models, proposal, iterations=ITERATIONS,
            on_model_failure="checkpoint", checkpoint_path=path, **options)
    return path


def state(proposal):
    return _comparable(proposal.get_adaptive_state())


@pytest.mark.parametrize("name", sorted(PROPOSALS))
def test_adapted_state_is_kept_when_a_new_chain_starts(tmp_path, name):
    path = stopped_run(tmp_path, proposal=name)
    checkpoint = tda.load_checkpoint(path)
    saved = _comparable(checkpoint["proposals"][0])

    proposal = tda.proposal_from_checkpoint(path)
    assert state(proposal) == saved
    # the proposal did adapt, so this is not the start-up state.
    assert saved != state(PROPOSALS[name]())

    # setting it up for a new chain (which tinyDA.sample() does) keeps the
    # adapted state, and the chain samples from there.
    chain = tda.Chain(posteriors_for("MH"), proposal, np.zeros(2))
    assert state(chain.proposal) == saved
    chain.sample(10, progressbar=False)
    if "t" in saved:
        assert chain.proposal.t == saved["t"] + 10


def test_adaptive_metropolis_keeps_its_sample_moments(tmp_path):
    path = stopped_run(tmp_path, proposal="am")
    saved = tda.load_checkpoint(path)["proposals"][0]
    proposal = tda.proposal_from_checkpoint(path)
    chain = tda.Chain(posteriors_for("MH"), proposal, np.ones(2))
    assert chain.proposal.AM_recursor.t == saved["AM_recursor"]["t"]
    assert np.array_equal(chain.proposal.AM_recursor.sigma, saved["AM_recursor"]["sigma"])


def test_dreamz_keeps_its_archive_and_draws_no_new_one(tmp_path):
    path = stopped_run(tmp_path, proposal="dreamz")
    saved = tda.load_checkpoint(path)["proposals"][0]
    proposal = tda.proposal_from_checkpoint(path)

    before = np.random.get_state()[1].copy()
    chain = tda.Chain(posteriors_for("MH"), proposal, np.zeros(2))
    assert np.array_equal(chain.proposal.Z, saved["Z"])
    # no random numbers were drawn for a new archive.
    assert np.array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize("kind", ["DA", "MLDA"])
def test_coarsest_proposal_of_da_and_mlda(tmp_path, kind):
    path = stopped_run(tmp_path, kind=kind, fail_on=60)
    proposal = tda.proposal_from_checkpoint(path)
    assert isinstance(proposal, tda.GaussianRandomWalk)
    chain = tda.load_checkpoint(path)["chains"][0]
    coarsest = chain.proposal
    while hasattr(coarsest, "is_local"):
        coarsest = coarsest.proposal
    assert state(proposal) == state(coarsest)
    assert proposal is not coarsest


def test_new_run_with_more_chains(tmp_path):
    path = stopped_run(tmp_path)
    saved = tda.load_checkpoint(path)["proposals"][0]
    proposal = tda.proposal_from_checkpoint(path)

    result = tda.sample(posteriors_for("MH"), proposal, 20, n_chains=3,
                        initial_parameters=np.zeros(2), seed=1, force_sequential=True)
    assert all(len(result["chain_{}".format(i)]) == 21 for i in range(3))
    # sample() works on copies: the warm proposal can be used again.
    assert state(proposal) == _comparable(saved)
    again = tda.sample(posteriors_for("MH"), proposal, 20,
                       initial_parameters=np.zeros(2), seed=1, force_sequential=True)
    assert [l.parameters.tolist() for l in again["chain_0"]] == [
        l.parameters.tolist() for l in result["chain_0"]
    ]


def test_chain_that_was_not_started(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    models = base_models("MH")
    models[0] = FailingModel(models[0], {12})
    with pytest.warns(UserWarning):
        run("MH", models, n_chains=2, on_model_failure="checkpoint", checkpoint_path=path)

    assert tda.load_checkpoint(path)["chains"][1] is None
    with pytest.raises(ValueError, match="not been started"):
        tda.proposal_from_checkpoint(path, chain=1)
    with pytest.raises(IndexError):
        tda.proposal_from_checkpoint(path, chain=2)
    # a loaded checkpoint can be given as well.
    tda.proposal_from_checkpoint(tda.load_checkpoint(path), chain=0)


@pytest.mark.ray
def test_multiple_try_kernel_is_kept(tmp_path):
    pytest.importorskip("ray")
    from tinyDA.ray import MultipleTry

    chain = tda.Chain(
        posteriors_for("MH"),
        MultipleTry(tda.GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True, period=3), 2),
        np.zeros(2),
    )
    chain.sample(15, progressbar=False)
    path = tda.save_checkpoint(tmp_path / "checkpoint.pkl", [chain])
    saved = state(chain.proposal)

    proposal = tda.proposal_from_checkpoint(path)
    new = tda.Chain(posteriors_for("MH"), proposal, np.zeros(2))
    assert state(new.proposal) == saved
    assert len(new.proposal.posteriors) == 2
    new.sample(5, progressbar=False)


@pytest.mark.ray
def test_dream_shares_the_saved_archive(tmp_path):
    pytest.importorskip("ray")
    path = tmp_path / "checkpoint.pkl"
    models = base_models("MH")
    models[0] = FailingModel(models[0], {40})
    with pytest.warns(UserWarning, match="Sampling stopped"):
        tda.sample(posteriors_for("MH", models), tda.DREAM(M0=10, adaptive=True, period=5),
                   ITERATIONS, initial_parameters=np.zeros(2), seed=1,
                   force_sequential=True, on_model_failure="checkpoint", checkpoint_path=path)
    saved = tda.load_checkpoint(path)["proposals"][0]

    proposal = tda.proposal_from_checkpoint(path)
    assert proposal.archive_reference is None
    result = tda.sample(posteriors_for("MH"), proposal, 10, n_chains=2,
                        initial_parameters=np.zeros(2), seed=2)
    assert len(result["chain_0"]) == len(result["chain_1"]) == 11

    # the archive that a new chain shares is the saved one (DREAM pushes its
    # archive to the shared one when it is set up).
    pushed = []
    proposal.update_archive = pushed.append
    tda.Chain(posteriors_for("MH"), proposal, np.zeros(2))
    assert np.array_equal(np.array(pushed), saved["Z"])
