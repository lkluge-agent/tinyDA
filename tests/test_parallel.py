"""Tests for stopping, saving and resuming parallel runs with Ray (tests F
and 42 of the plan in misc/graceful_exit_plan.md)."""

import os
import signal

import numpy as np
import pytest

ray = pytest.importorskip("ray")

pytestmark = pytest.mark.ray

import tinyDA as tda
import tinyDA.sampler as sampler_module
from tinyDA.proposal import DREAM, GaussianRandomWalk
from tinyDA.ray import MultipleTry

from failing_models import FailingModel, LocalFailingModel, OnceModel, identity_model
from chain_helpers import PROPOSALS, assert_consistent, base_models
from test_resume import (
    AEM,
    ITERATIONS,
    KINDS,
    SEED,
    SUBCHAIN,
    assert_same_result,
    posteriors_for,
)


@pytest.fixture(autouse=True)
def ray_started():
    if not ray.is_initialized():
        ray.init()


def run_parallel(kind, models=None, n_chains=2, **options):
    options.setdefault("initial_parameters", np.zeros(2))
    options.setdefault("seed", SEED)
    return tda.sample(
        posteriors_for(kind, models),
        PROPOSALS["grw"](),
        ITERATIONS,
        n_chains=n_chains,
        subchain_length=SUBCHAIN[kind],
        adaptive_error_model=AEM[kind],
        **options,
    )


def once(kind, tmp_path, call, level=0, **kwargs):
    models = base_models(kind)
    models[level] = OnceModel(models[level], call, tmp_path / "token", **kwargs)
    return models


def iterations_of(checkpoint):
    return checkpoint["iterations_completed"]


@pytest.fixture(scope="module")
def references():
    """Uninterrupted runs, which are the same in parallel and sequentially."""
    if not ray.is_initialized():
        ray.init()
    return {kind: run_parallel(kind) for kind in KINDS}


def test_parallel_equals_sequential(references):
    for kind in KINDS:
        assert_same_result(run_parallel(kind, force_sequential=True), references[kind])


# --------------------------------------------------------------------------------------------
# 24. one chain fails, the other finishes


@pytest.mark.parametrize("kind", KINDS)
def test_failure_in_one_chain(tmp_path, references, kind):
    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="Sampling stopped"):
        partial = run_parallel(
            kind, once(kind, tmp_path, 12), on_model_failure="checkpoint", checkpoint_path=path
        )
    assert partial["status"] == "incomplete"

    checkpoint = tda.load_checkpoint(path)
    failed = checkpoint["failed_chain"]
    other = 1 - failed
    # the other chain finished.
    assert iterations_of(checkpoint)[other] == ITERATIONS
    assert 0 < iterations_of(checkpoint)[failed] < ITERATIONS
    assert "simulated model crash" in checkpoint["traceback"]
    for chain in checkpoint["chains"]:
        assert_consistent(chain)

    # resumed in parallel, or sequentially, the result is the same.
    assert_same_result(tda.resume(path, posteriors=posteriors_for(kind)), references[kind])
    assert_same_result(
        tda.resume(path, posteriors=posteriors_for(kind), force_sequential=True),
        references[kind],
    )


def test_raise_mode_lets_the_other_chain_finish(tmp_path, references):
    path = tmp_path / "checkpoint.pkl"
    with pytest.raises(tda.SamplingInterrupted) as excinfo:
        run_parallel("MH", once("MH", tmp_path, 12), on_model_failure="raise", checkpoint_path=path)
    assert sorted(excinfo.value.result["iterations_completed"]) == [10, ITERATIONS]
    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), references["MH"])


def test_sequential_run_resumed_in_parallel(tmp_path, references):
    path = tmp_path / "checkpoint.pkl"
    models = base_models("DA")
    models[0] = FailingModel(models[0], {15})
    with pytest.warns(UserWarning, match="Sampling stopped"):
        run_parallel("DA", models, force_sequential=True, on_model_failure="checkpoint",
                     checkpoint_path=path)
    resumed = tda.resume(path, posteriors=posteriors_for("DA"), force_sequential=False)
    assert_same_result(resumed, references["DA"])


# 25.
def test_failure_at_the_initial_point_in_parallel(tmp_path, references):
    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="Sampling stopped"):
        run_parallel("MH", once("MH", tmp_path, 1), on_model_failure="checkpoint", checkpoint_path=path)

    checkpoint = tda.load_checkpoint(path)
    failed = checkpoint["failed_chain"]
    assert checkpoint["chains"][failed] is None
    assert [entry["chain"] for entry in checkpoint["pending"]] == [failed]
    assert iterations_of(checkpoint)[1 - failed] == ITERATIONS

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), references["MH"])


def test_actor_that_dies(tmp_path, references):
    """A crash of the process (not a failed model evaluation): the other
    chain's state is saved, and the error is raised."""
    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="stopped with an error"):
        with pytest.raises(ray.exceptions.RayActorError):
            run_parallel("MH", once("MH", tmp_path, 12, action="exit", delay=0.01),
                         checkpoint_path=path)

    # the chain of the dead actor starts again; the result is the same.
    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), references["MH"])


# --------------------------------------------------------------------------------------------
# periodic checkpoints in parallel


@pytest.mark.parametrize("kind", ["MH", "MLDA"])
def test_periodic_checkpoint_in_parallel(tmp_path, references, kind):
    path = tmp_path / "checkpoint.pkl"
    out = run_parallel(
        kind, once(kind, tmp_path, 20, action="none", delay=0.005), checkpoint_path=path,
        checkpoint_interval=0,
    )
    assert_same_result(out, references[kind])
    assert tda.checkpoint_to_result(path)["status"] == "complete"


def test_periodic_copy_is_used_when_an_actor_dies(tmp_path, references):
    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning):
        with pytest.raises(ray.exceptions.RayActorError):
            # slow enough that the driver takes copies (every 0.05 s) before
            # the actor dies.
            run_parallel("MH", once("MH", tmp_path, 20, action="exit", delay=0.05),
                         checkpoint_path=path, checkpoint_interval=0)

    # the other chain finished (a dead actor does not stop the periodic
    # copies of the others), and the dead chain was saved from its latest
    # copy, part way.
    checkpoint = tda.load_checkpoint(path)
    dead = checkpoint["failed_chain"]
    assert iterations_of(checkpoint)[1 - dead] == ITERATIONS
    assert 0 < iterations_of(checkpoint)[dead] < ITERATIONS
    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), references["MH"])


# --------------------------------------------------------------------------------------------
# 42. signals in parallel


def handlers():
    names = ["SIGINT", "SIGTERM", "SIGUSR1"]
    return {name: signal.getsignal(getattr(signal, name)) for name in names if hasattr(signal, name)}


# SIGTERM ('immediate') for every sampler; SIGUSR1 ('finish_iteration') only
# for MLDA, since the modes differ in the driver, not per sampler (the
# sequential tests in test_interrupt.py cover both modes for every sampler).
SIGNAL_CASES = [("SIGTERM", kind) for kind in KINDS]
if hasattr(signal, "SIGUSR1"):
    SIGNAL_CASES.append(("SIGUSR1", "MLDA"))


@pytest.mark.parametrize("name, kind", SIGNAL_CASES)
def test_signal_stops_all_chains(tmp_path, references, kind, name):
    before = handlers()
    path = tmp_path / "checkpoint.pkl"
    models = once(kind, tmp_path, 8, action="signal", signal_name=name,
                  target_pid=os.getpid(), delay=0.01)
    with pytest.warns(UserWarning, match="Sampling was interrupted"):
        partial = run_parallel(kind, models, checkpoint_path=path)
    assert partial["status"] == "interrupted"
    assert partial["signal"] == name
    assert handlers() == before

    checkpoint = tda.load_checkpoint(path)
    # both chains stopped part way (a chain whose actor had not started yet
    # is still pending).
    assert all(n < ITERATIONS for n in iterations_of(checkpoint))
    assert max(iterations_of(checkpoint)) > 0
    for chain in checkpoint["chains"]:
        if chain is not None:
            assert_consistent(chain)
            assert not chain.failed

    assert_same_result(tda.resume(path, posteriors=posteriors_for(kind)), references[kind])


def test_chain_that_does_not_stop_in_time(tmp_path, references, monkeypatch):
    """The model of one chain blocks after the signal: that chain is saved
    from its latest periodic copy."""
    monkeypatch.setattr(sampler_module, "PARALLEL_STOP_TIMEOUT", 0.5)
    path = tmp_path / "checkpoint.pkl"
    models = once("MH", tmp_path, 8, action="signal", signal_name="SIGTERM",
                  target_pid=os.getpid(), sleep=5.0, delay=0.01)
    with pytest.warns(UserWarning) as record:
        partial = run_parallel("MH", models, checkpoint_path=path, checkpoint_interval=0)
    assert partial["status"] == "interrupted"
    assert any("did not stop in time" in str(w.message) for w in record)

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), references["MH"])


# --------------------------------------------------------------------------------------------
# 26. MultipleTry


def test_multiple_try_is_reconnected(tmp_path):
    def run_mtm(models, **options):
        return tda.sample(
            posteriors_for("MH", models),
            MultipleTry(GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True, period=5), 2),
            ITERATIONS,
            initial_parameters=np.zeros(2),
            seed=SEED,
            **options,
        )

    with pytest.warns(UserWarning):
        reference = run_mtm(None)

    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="Sampling stopped"):
        # the remote posteriors have copies of the model, which do not fail.
        run_mtm([LocalFailingModel(identity_model, {12})], on_model_failure="checkpoint",
                checkpoint_path=path)

    saved = tda.load_checkpoint(path)["chains"][0].proposal
    assert saved.posteriors == [None, None]

    resumed = tda.resume(path, posteriors=posteriors_for("MH"))
    assert_same_result(resumed, reference)


def test_reconnect_keeps_the_kernel_adaptation(tmp_path):
    proposal = MultipleTry(GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True, period=3), 2)
    chain = tda.Chain(posteriors_for("MH"), proposal, np.zeros(2))
    chain.sample(10, progressbar=False)
    state = proposal.kernel.get_adaptive_state()

    proposal.reconnect(chain.posterior)
    assert len(proposal.posteriors) == 2
    assert all(p is not None for p in proposal.posteriors)
    after = proposal.kernel.get_adaptive_state()
    assert after["t"] == state["t"]
    assert after["scaling"] == state["scaling"]
    assert np.array_equal(after["C"], state["C"])


# --------------------------------------------------------------------------------------------
# 27. DREAM's shared archive


def test_dream_archive_is_saved_and_restored(tmp_path):
    def run_dream(models, **options):
        return tda.sample(
            posteriors_for("MH", models),
            DREAM(M0=10, adaptive=True, period=5),
            ITERATIONS,
            n_chains=2,
            initial_parameters=np.zeros(2),
            seed=SEED,
            **options,
        )

    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="Sampling stopped"):
        run_dream(once("MH", tmp_path, 12), on_model_failure="checkpoint", checkpoint_path=path)

    checkpoint = tda.load_checkpoint(path)
    archive = checkpoint["dream_archive"]
    assert len(archive) == 2
    assert all(isinstance(a, np.ndarray) and a.shape[1] == 2 for a in archive)

    # the archive manager is created again with the saved contents, and the
    # proposals are linked to it.
    manager = sampler_module._reconnect(checkpoint["chains"], checkpoint["pending"], archive)
    restored = ray.get(manager.get_state.remote())
    for a, b in zip(restored, archive):
        assert np.array_equal(a, b)
    for chain in checkpoint["chains"]:
        assert chain.proposal.archive_reference is manager

    resumed = tda.resume(path, posteriors=posteriors_for("MH"))
    assert len(resumed["chain_0"]) == len(resumed["chain_1"]) == ITERATIONS + 1
