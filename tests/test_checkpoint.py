"""Tests for saving and loading checkpoints (tests C of the plan in
misc/graceful_exit_plan.md)."""

import os
import pickle
import warnings

import numpy as np
import pytest

import tinyDA as tda
from tinyDA.chain import Chain, DAChain, MLDAChain
from tinyDA.checkpoint import MissingPosterior, SavedError
from tinyDA.exceptions import ModelEvaluationError
from tinyDA.posterior import Posterior
from tinyDA.proposal import GaussianRandomWalk
from tinyDA.rng import spawn_chain_states

from failing_models import (
    FailingModel,
    UnpicklableError,
    UnpicklableModel,
    identity_model,
)
from chain_helpers import (
    LIST_NAMES,
    PROPOSALS,
    assert_consistent,
    assert_same_state,
    base_models,
    build,
    iterations_done,
    levels,
)

KINDS = ["MH", "DA", "MLDA"]
AEM = {"MH": None, "DA": "state-independent", "MLDA": "state-independent"}


def make_chain(kind, proposal="grw", seed=5, iterations=20, models=None, **options):
    _, states = spawn_chain_states(seed, 1)
    chain = build(
        kind,
        models or base_models(kind),
        proposal,
        states[0],
        adaptive_error_model=AEM[kind],
        **options,
    )
    if iterations:
        chain.sample(iterations, progressbar=False)
    return chain


def save_and_load(tmp_path, chains, **kwargs):
    path = tda.save_checkpoint(tmp_path / "checkpoint.pkl", chains, **kwargs)
    return tda.load_checkpoint(path, posteriors=kwargs.get("posteriors"))


def sharing(chain):
    """The pattern in which links and their parameter arrays are shared
    between the lists and levels of a chain: equal patterns mean that the
    same objects are shared."""

    ids = {}
    pattern = []
    for obj in levels(chain):
        for name in LIST_NAMES:
            value = getattr(obj, name, None)
            if not value or not hasattr(value[0], "parameters"):
                continue
            for link in value:
                pattern.append(ids.setdefault(id(link), len(ids)))
                pattern.append(ids.setdefault(id(link.parameters), len(ids)))
    return pattern


# --------------------------------------------------------------------------------------------
# 10. what is saved


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_contents(tmp_path, kind):
    chain = make_chain(kind)
    checkpoint = save_and_load(tmp_path, [chain], iterations=30, seed=[1, 2])

    assert checkpoint["version"] == tda.__version__
    assert checkpoint["sampler"] == kind
    assert checkpoint["settings"]["iterations"] == 30
    assert checkpoint["settings"]["n_chains"] == 1
    assert checkpoint["seed"] == [1, 2]
    assert checkpoint["iterations_completed"] == [20]
    assert checkpoint["missing_posteriors"] == []
    assert checkpoint["pending"] == []
    assert checkpoint["failed_chain"] is None
    assert checkpoint["error"] is None

    loaded = checkpoint["chains"][0]
    assert type(loaded) is type(chain)
    assert_same_state(loaded, chain)
    assert_consistent(loaded)

    # the adaptive state of the proposal, for inspection.
    assert checkpoint["proposals"][0].keys() == chain.proposal.get_adaptive_state().keys()


def test_settings_are_read_from_the_chains(tmp_path):
    da = make_chain("DA", subchain_length=4, store_coarse_chain=False)
    settings = save_and_load(tmp_path, [da])["settings"]
    assert settings["sampler"] == "DA"
    assert settings["levels"] == 2
    assert settings["subchain_length"] == 4
    assert settings["store_coarse_chain"] is False
    assert settings["adaptive_error_model"] == "state-independent"

    mlda = make_chain("MLDA", subchain_lengths=[4, 2], randomize_subchain_length=True)
    settings = save_and_load(tmp_path, [mlda])["settings"]
    assert settings["sampler"] == "MLDA"
    assert settings["levels"] == 3
    assert settings["subchain_lengths"] == [4, 2]
    assert settings["randomize_subchain_length"] is True

    # given settings are kept.
    settings = save_and_load(tmp_path, [mlda], settings={"force_sequential": True})["settings"]
    assert settings["force_sequential"] is True


def _proposal_cases():
    cases = []
    for kind in KINDS:
        for proposal in sorted(PROPOSALS):
            # adaptive pCN can scale beyond 1 with this posterior in MLDA,
            # which is a problem of the proposal, not of checkpoints.
            if kind == "MLDA" and proposal == "pcn":
                continue
            cases.append((kind, proposal))
    return cases


@pytest.mark.parametrize("kind, proposal", _proposal_cases())
def test_loaded_chain_continues_like_the_original(tmp_path, kind, proposal):
    """Everything a chain needs is saved: continuing the loaded chain gives
    the same result as continuing the original one."""

    chain = make_chain(kind, proposal)
    loaded = save_and_load(tmp_path, [chain])["chains"][0]
    assert_same_state(loaded, chain)

    chain.sample(10, progressbar=False)
    loaded.sample(10, progressbar=False)
    assert_same_state(loaded, chain)


@pytest.mark.parametrize("kind", ["DA", "MLDA"])
@pytest.mark.parametrize("store_coarse_chain", [True, False])
@pytest.mark.parametrize("randomize", [False, True])
def test_options_are_kept(tmp_path, kind, store_coarse_chain, randomize):
    if randomize and not store_coarse_chain:
        pytest.skip("randomized subchain lengths need the coarse chain")
    chain = make_chain(
        kind, store_coarse_chain=store_coarse_chain, randomize_subchain_length=randomize
    )
    loaded = save_and_load(tmp_path, [chain])["chains"][0]
    chain.sample(10, progressbar=False)
    loaded.sample(10, progressbar=False)
    assert_same_state(loaded, chain)


def test_several_chains_and_pending_chains(tmp_path):
    _, states = spawn_chain_states(3, 3)
    chains = [
        make_chain("MH", seed=3, iterations=15),
        make_chain("MH", seed=4, iterations=7),
        None,
    ]
    pending = [
        {
            "chain": 2,
            "initial_parameters": np.ones(2),
            "proposal": GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True),
            "rng_state": states[2],
        }
    ]
    checkpoint = save_and_load(tmp_path, chains, iterations=15, pending=pending)

    assert checkpoint["iterations_completed"] == [15, 7, 0]
    assert checkpoint["chains"][2] is None
    assert checkpoint["proposals"][2] is None
    saved = checkpoint["pending"][0]
    assert saved["chain"] == 2
    assert np.array_equal(saved["initial_parameters"], np.ones(2))
    assert isinstance(saved["proposal"], GaussianRandomWalk)
    assert saved["rng_state"][0] == states[2][0]
    assert np.array_equal(saved["rng_state"][1], states[2][1])
    for i in (0, 1):
        assert_same_state(checkpoint["chains"][i], chains[i])


def test_shared_posterior_stays_shared(tmp_path):
    """Chains that shared a posterior (sequential sampling) still do."""
    _, states = spawn_chain_states(1, 2)
    posterior = build("MH", [identity_model]).posterior
    chains = []
    for state in states:
        chain = Chain(
            posterior, GaussianRandomWalk(C=0.1 * np.eye(2)), np.zeros(2), rng_state=state
        )
        chain.sample(5, progressbar=False)
        chains.append(chain)

    loaded = save_and_load(tmp_path, chains)["chains"]
    assert loaded[0].posterior is loaded[1].posterior
    assert isinstance(loaded[0].posterior, Posterior)
    assert loaded[0].posterior is not posterior


def test_nothing_to_save(tmp_path):
    with pytest.raises(ValueError, match="nothing to save"):
        tda.save_checkpoint(tmp_path / "c.pkl", [None])


# --------------------------------------------------------------------------------------------
# 11. shared links stay shared


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("store_coarse_chain", [True, False])
def test_link_identity_is_kept(tmp_path, kind, store_coarse_chain):
    options = {} if kind == "MH" else {"store_coarse_chain": store_coarse_chain}
    chain = make_chain(kind, **options)
    loaded = save_and_load(tmp_path, [chain])["chains"][0]

    assert sharing(loaded) == sharing(chain)
    assert_consistent(loaded)

    if kind == "MLDA":
        # the levels end at the same state, which align_chain relies on.
        finest = loaded.chain[-1].parameters
        for level in levels(loaded)[1:]:
            assert level.chain[-1].parameters is finest
        loaded.sample(1, progressbar=False)
        assert iterations_done(loaded) == 21


def test_links_shared_between_chains_stay_shared(tmp_path):
    """All chains are saved in one pass, so links that two chains share
    (here, because the second chain continues from the first one) are
    still shared after loading."""
    first = make_chain("MH")
    second = make_chain("MH", iterations=0)
    second.chain = list(first.chain)
    second.accepted = list(first.accepted)

    loaded = save_and_load(tmp_path, [first, second])["chains"]
    assert all(a is b for a, b in zip(loaded[0].chain, loaded[1].chain))


# --------------------------------------------------------------------------------------------
# 12. writing is atomic


def test_existing_checkpoint_is_replaced(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    tda.save_checkpoint(path, [make_chain("MH", iterations=5)])
    tda.save_checkpoint(path, [make_chain("MH", iterations=8)])

    assert tda.load_checkpoint(path)["iterations_completed"] == [8]
    assert os.listdir(tmp_path) == ["checkpoint.pkl"]


def test_failed_write_keeps_the_old_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pkl"
    tda.save_checkpoint(path, [make_chain("MH", iterations=5)])

    def broken_replace(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        tda.save_checkpoint(path, [make_chain("MH", iterations=8)])
    monkeypatch.undo()

    assert tda.load_checkpoint(path)["iterations_completed"] == [5]
    assert os.listdir(tmp_path) == ["checkpoint.pkl"]


def test_unpicklable_chain_does_not_touch_the_old_checkpoint(tmp_path):
    import threading

    path = tmp_path / "checkpoint.pkl"
    tda.save_checkpoint(path, [make_chain("MH", iterations=5)])

    chain = make_chain("MH", iterations=8)
    chain.proposal.lock = threading.Lock()
    with pytest.raises(Exception):
        tda.save_checkpoint(path, [chain])

    assert tda.load_checkpoint(path)["iterations_completed"] == [5]
    assert os.listdir(tmp_path) == ["checkpoint.pkl"]


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "other.pkl"
    with open(path, "wb") as file:
        pickle.dump({"a": 1}, file)
    with pytest.raises(ValueError, match="not a tinyDA checkpoint"):
        tda.load_checkpoint(path)


# --------------------------------------------------------------------------------------------
# 13. posteriors that cannot be pickled


@pytest.mark.parametrize("kind, unpicklable_level", [("MH", 0), ("DA", 1), ("MLDA", 0)])
def test_unpicklable_posterior(tmp_path, kind, unpicklable_level):
    models = base_models(kind)
    models[unpicklable_level] = UnpicklableModel(models[unpicklable_level])
    chain = make_chain(kind, models=models)

    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match=r"level\(s\) \[{}\]".format(unpicklable_level)):
        tda.save_checkpoint(path, [chain])

    checkpoint = tda.load_checkpoint(path)
    assert checkpoint["missing_posteriors"] == [unpicklable_level]
    loaded = checkpoint["chains"][0]
    posteriors = tda.checkpoint.get_posteriors(loaded)
    missing = posteriors[unpicklable_level]
    assert isinstance(missing, MissingPosterior)
    with pytest.raises(AttributeError, match="Pass the posteriors to tinyDA.resume"):
        missing.create_link(np.zeros(2))
    # the other posteriors were saved.
    for level, posterior in enumerate(posteriors):
        if level != unpicklable_level:
            assert isinstance(posterior, Posterior)

    # the samples can still be read.
    assert_consistent(loaded)
    assert tda.checkpoint_to_result(checkpoint)["iterations_completed"] == [20]

    # with the posteriors given again, the chain continues like the original.
    given = tda.checkpoint.get_posteriors(chain)
    checkpoint = tda.load_checkpoint(path, posteriors=given)
    assert checkpoint["missing_posteriors"] == []
    loaded = checkpoint["chains"][0]
    assert tda.checkpoint.get_posteriors(loaded) == given

    chain.sample(10, progressbar=False)
    loaded.sample(10, progressbar=False)
    assert_same_state(loaded, chain)


def test_given_posteriors_replace_the_saved_ones(tmp_path):
    chain = make_chain("DA")
    path = tda.save_checkpoint(tmp_path / "c.pkl", [chain])
    given = tda.checkpoint.get_posteriors(build("DA", base_models("DA")))

    loaded = tda.load_checkpoint(path, posteriors=given)["chains"][0]
    assert loaded.posterior_coarse is given[0]
    assert loaded.posterior_fine is given[1]

    with pytest.raises(ValueError, match="2 level"):
        tda.load_checkpoint(path, posteriors=given[:1])


def test_mala_posterior_reference_is_restored(tmp_path):
    """MALA keeps a reference to the posterior: it is the chain's posterior
    after loading, also when the posteriors are given again."""
    chain = make_chain("MH", "mala")
    path = tda.save_checkpoint(tmp_path / "c.pkl", [chain])

    loaded = tda.load_checkpoint(path)["chains"][0]
    assert loaded.proposal.posterior is loaded.posterior

    given = build("MH", base_models("MH")).posterior
    loaded = tda.load_checkpoint(path, posteriors=[given])["chains"][0]
    assert loaded.posterior is given
    assert loaded.proposal.posterior is given


# --------------------------------------------------------------------------------------------
# errors in the checkpoint


def test_error_of_the_failed_chain(tmp_path):
    models = [FailingModel(identity_model, {12})]
    chain = make_chain("MH", models=models, iterations=0, on_model_failure="raise")
    with pytest.raises(ModelEvaluationError):
        chain.sample(20, progressbar=False)

    checkpoint = save_and_load(tmp_path, [chain], failed_chain=0)
    assert checkpoint["failed_chain"] == 0
    assert checkpoint["error"].startswith("ModelEvaluationError")
    assert "simulated model crash" in checkpoint["traceback"]

    loaded = checkpoint["chains"][0]
    assert isinstance(loaded.failure, ModelEvaluationError)
    assert isinstance(loaded.failure.__cause__, RuntimeError)
    assert loaded.failed


def test_unpicklable_error_is_replaced(tmp_path):
    chain = make_chain("MH")
    try:
        raise UnpicklableError(7, "license server down")
    except UnpicklableError as error:
        chain.failure = error

    checkpoint = save_and_load(tmp_path, [chain], failed_chain=0)
    assert checkpoint["error"] == "UnpicklableError: code 7: license server down"
    failure = checkpoint["chains"][0].failure
    assert isinstance(failure, SavedError)
    assert str(failure) == "UnpicklableError: code 7: license server down"
    assert "license server down" in failure.traceback


# --------------------------------------------------------------------------------------------
# 14. samples from a checkpoint


def _to_inference_data(result, kind):
    pytest.importorskip("arviz")
    level = {"MH": "fine", "DA": "fine", "MLDA": result.get("levels", 1) - 1}[kind]
    return tda.to_inference_data(result, level=level)


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_to_result_incomplete(tmp_path, kind):
    chains = [
        make_chain(kind, seed=1, iterations=20),
        make_chain(kind, seed=2, iterations=12),
        None,
    ]
    tda.save_checkpoint(tmp_path / "c.pkl", chains, iterations=20)
    result = tda.checkpoint_to_result(tmp_path / "c.pkl")

    assert result["sampler"] == kind
    assert result["status"] == "incomplete"
    assert result["n_chains"] == 2
    assert result["chain_indices"] == [0, 1]
    assert result["iterations_completed"] == [20, 12, 0]
    assert result["iterations_target"] == 20
    assert result["iterations"] == 13
    assert set(result["failed_evaluations"]) == {0, 1}

    fine = {"MH": "chain_{}", "DA": "chain_fine_{}", "MLDA": "chain_l2_{}"}[kind]
    assert len(result[fine.format(0)]) == len(result[fine.format(1)]) == 13
    # trimming does not change the chains.
    assert iterations_done(chains[0]) == 20

    idata = _to_inference_data(result, kind)
    assert idata.posterior.sizes["chain"] == 2
    assert idata.posterior.sizes["draw"] == 13

    untrimmed = tda.checkpoint_to_result(tmp_path / "c.pkl", trim=False)
    assert untrimmed["iterations"] == [21, 13]
    assert len(untrimmed[fine.format(0)]) == 21
    assert len(untrimmed[fine.format(1)]) == 13


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_to_result_complete_matches_sample_output(tmp_path, kind):
    """A complete checkpoint gives the same output as tinyDA.sample()."""

    posteriors = tda.checkpoint.get_posteriors(
        build(kind, base_models(kind), adaptive_error_model=AEM[kind])
    )
    options = {}
    if kind == "DA":
        options = {"subchain_length": 3, "adaptive_error_model": AEM[kind]}
    if kind == "MLDA":
        options = {"subchain_length": [3, 2], "adaptive_error_model": AEM[kind]}

    def run():
        return tda.sample(
            posteriors if kind != "MH" else posteriors[0],
            PROPOSALS["grw"](),
            15,
            n_chains=2,
            initial_parameters=np.zeros(2),
            force_sequential=True,
            seed=11,
            **options,
        )

    reference = run()

    # rebuild the same chains, and save them.
    _, states = spawn_chain_states(11, 2)
    chains = []
    for state in states:
        chain = build(kind, base_models(kind), "grw", state, adaptive_error_model=AEM[kind])
        chain.sample(15, progressbar=False)
        chains.append(chain)
    tda.save_checkpoint(tmp_path / "c.pkl", chains, iterations=15, seed=reference["seed"])
    result = tda.checkpoint_to_result(tmp_path / "c.pkl")

    assert result["status"] == "complete"
    assert set(reference) <= set(result)
    for key, value in reference.items():
        if isinstance(value, list) and value and hasattr(value[0], "parameters"):
            assert [link.parameters.tolist() for link in result[key]] == [
                link.parameters.tolist() for link in value
            ], key
        elif key != "failed_evaluations":
            assert result[key] == value, key


# --------------------------------------------------------------------------------------------
# Ray handles are not saved


@pytest.mark.ray
def test_ray_handles_are_saved_as_none(tmp_path):
    pytest.importorskip("ray")
    from tinyDA.ray import MultipleTry

    _, states = spawn_chain_states(2, 1)
    posterior = build("MH", base_models("MH")).posterior
    proposal = MultipleTry(GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True, period=3), 2)
    chain = Chain(posterior, proposal, np.zeros(2), rng_state=states[0])
    chain.sample(8, progressbar=False)
    assert len(chain.proposal.posteriors) == 2

    loaded = save_and_load(tmp_path, [chain])["chains"][0]
    assert loaded.proposal.posteriors == [None, None]
    kernel, original = loaded.proposal.kernel, chain.proposal.kernel
    assert kernel.t == original.t
    assert kernel.scaling == original.scaling
    assert np.array_equal(kernel.C, original.C)
