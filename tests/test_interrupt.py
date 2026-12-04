"""Tests for the graceful exit on signals (tests H of the plan in
misc/graceful_exit_plan.md). The models send the signals to their own
process on given calls, so the tests are deterministic. With the initial
parameters given, call 1 evaluates the initial point and call k + 1 the
proposal of iteration k (MH)."""

import os
import signal
import threading

import numpy as np
import pytest

import tinyDA as tda
import tinyDA.sampler as sampler_module
from tinyDA.interrupt import interrupt_requested

from failing_models import CatchingModel, SignalingModel, FailingModel, identity_model
from chain_helpers import assert_consistent, base_models
from test_resume import (
    ITERATIONS,
    KINDS,
    assert_same_result,
    posteriors_for,
    run,
)

needs_sigusr1 = pytest.mark.skipif(
    not hasattr(signal, "SIGUSR1"), reason="the platform has no SIGUSR1"
)

SIGNALS = ["SIGINT", "SIGTERM"] + (["SIGUSR1"] if hasattr(signal, "SIGUSR1") else [])


def handlers():
    return {name: signal.getsignal(getattr(signal, name)) for name in SIGNALS}


def signaling(kind, call, names, level=0, model_class=SignalingModel, **kwargs):
    models = base_models(kind)
    models[level] = model_class(models[level], {call: names}, **kwargs)
    return models


def interrupt(kind, models, path, **options):
    with pytest.warns(UserWarning, match="Sampling was interrupted") as record:
        partial = run(kind, models, checkpoint_path=path, **options)
    assert partial["status"] == "interrupted"
    assert os.path.exists(path)
    return partial, str(record[0].message)


@pytest.fixture(autouse=True)
def no_interrupt_left():
    before = handlers()
    yield
    # the handlers are restored, and no interruption is left behind.
    assert handlers() == before
    assert interrupt_requested() is None


# --------------------------------------------------------------------------------------------
# 36. 'immediate' signals


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_immediate_signal_saves_and_resumes_exactly(tmp_path, kind, name):
    reference = run(kind)
    path = tmp_path / "checkpoint.pkl"
    models = signaling(kind, 8, [name], level=len(base_models(kind)) - 1)
    partial, message = interrupt(kind, models, path)

    assert partial["signal"] == name
    assert name in message and "tinyDA.resume" in message
    done = partial["iterations_completed"][0]
    assert 0 < done < ITERATIONS

    checkpoint = tda.load_checkpoint(path)
    chain = checkpoint["chains"][0]
    assert_consistent(chain)
    assert not chain.failed
    assert checkpoint["error"].startswith("Interrupted")

    resumed = tda.resume(path, posteriors=posteriors_for(kind))
    assert_same_result(resumed, reference)


def test_immediate_signal_rolls_back_the_iteration(tmp_path):
    partial, _ = interrupt("MH", signaling("MH", 12, ["SIGTERM"]), tmp_path / "c.pkl")
    # call 12 is iteration 11, which is rolled back.
    assert partial["iterations_completed"] == [10]
    assert len(partial["chain_0"]) == 11


def test_signal_while_building_a_chain(tmp_path):
    """A signal at the initial point: the chain stays pending."""
    reference = run("DA", n_chains=2)
    path = tmp_path / "c.pkl"
    partial, _ = interrupt("DA", signaling("DA", 1, ["SIGTERM"], level=1), path, n_chains=2)
    assert partial["n_chains"] == 0
    assert partial["iterations_completed"] == [0, 0]
    assert [entry["chain"] for entry in tda.load_checkpoint(path)["pending"]] == [0, 1]

    resumed = tda.resume(path, posteriors=posteriors_for("DA"))
    assert_same_result(resumed, reference)


def test_resume_can_be_interrupted_again(tmp_path):
    reference = run("MH")
    path = tmp_path / "c.pkl"
    first, _ = interrupt("MH", signaling("MH", 10, ["SIGINT"]), path)

    with pytest.warns(UserWarning, match="interrupted by SIGTERM"):
        second = tda.resume(
            path, posteriors=posteriors_for("MH", signaling("MH", 8, ["SIGTERM"]))
        )
    assert second["status"] == "interrupted"
    assert first["iterations_completed"][0] < second["iterations_completed"][0] < ITERATIONS

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), reference)


# --------------------------------------------------------------------------------------------
# 37. the interrupted model run is not a failure


@needs_sigusr1
def test_model_killed_by_the_signal_is_not_a_failure(tmp_path):
    """The early warning also reaches the model, which dies: its failure is
    rolled back, not rejected or recorded."""
    reference = run("MH")
    path = tmp_path / "c.pkl"
    models = signaling("MH", 12, ["SIGUSR1"], then_raise=True)
    partial, _ = interrupt("MH", models, path)

    assert partial["iterations_completed"] == [10]
    assert partial["failed_evaluations"] == {0: []}
    assert tda.load_checkpoint(path)["chains"][0].failures.consecutive_failures == 0

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), reference)


@pytest.mark.parametrize("on_model_failure", ["raise", "checkpoint"])
@needs_sigusr1
def test_killed_model_is_an_interruption_in_any_mode(tmp_path, on_model_failure):
    models = signaling("MH", 12, ["SIGUSR1"], then_raise=True)
    partial, _ = interrupt("MH", models, tmp_path / "c.pkl", on_model_failure=on_model_failure)
    assert partial["iterations_completed"] == [10]


def test_model_that_catches_the_interruption(tmp_path):
    """A wrapper that catches everything and returns None still stops the
    run, and its None is not recorded as a failure."""
    models = signaling("MH", 12, ["SIGTERM"], model_class=CatchingModel)
    partial, _ = interrupt("MH", models, tmp_path / "c.pkl")
    assert partial["iterations_completed"] == [10]
    assert partial["failed_evaluations"] == {0: []}


def test_failures_after_the_run_are_failures_again():
    interrupt("MH", signaling("MH", 5, ["SIGTERM"]), "c.pkl")
    out = run("MH", [FailingModel(identity_model, {5})])
    assert len(out["failed_evaluations"][0]) == 1


# --------------------------------------------------------------------------------------------
# 38. 'finish_iteration' signals


@needs_sigusr1
def test_early_warning_finishes_the_iteration(tmp_path):
    reference = run("MH")
    path = tmp_path / "c.pkl"
    partial, message = interrupt("MH", signaling("MH", 12, ["SIGUSR1"]), path)

    # iteration 11 is finished (with SIGTERM it would be rolled back).
    assert partial["signal"] == "SIGUSR1"
    assert partial["iterations_completed"] == [11]
    assert "after finishing the iteration" in message
    # the model run in progress is kept.
    assert np.array_equal(partial["chain_0"][-1].parameters, reference["chain_0"][11].parameters)

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), reference)


@pytest.mark.parametrize("kind", ["DA", "MLDA"])
@needs_sigusr1
def test_early_warning_multilevel(tmp_path, kind):
    reference = run(kind)
    path = tmp_path / "c.pkl"
    partial, _ = interrupt(kind, signaling(kind, 10, ["SIGUSR1"]), path)
    assert 0 < partial["iterations_completed"][0] < ITERATIONS
    assert_consistent(tda.load_checkpoint(path)["chains"][0])
    assert_same_result(tda.resume(path, posteriors=posteriors_for(kind)), reference)


@needs_sigusr1
def test_early_warning_leaves_later_chains_pending(tmp_path):
    reference = run("MH", n_chains=3)
    path = tmp_path / "c.pkl"
    partial, _ = interrupt("MH", signaling("MH", 12, ["SIGUSR1"]), path, n_chains=3)
    assert partial["iterations_completed"] == [11, 0, 0]
    checkpoint = tda.load_checkpoint(path)
    assert checkpoint["chains"][1:] == [None, None]
    assert [entry["chain"] for entry in checkpoint["pending"]] == [1, 2]

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), reference)


@needs_sigusr1
def test_early_warning_at_the_last_iteration_of_a_chain(tmp_path):
    """Chain 0 finishes its last iteration; chain 1 is not started."""
    path = tmp_path / "c.pkl"
    partial, _ = interrupt(
        "MH", signaling("MH", ITERATIONS + 1, ["SIGUSR1"]), path, n_chains=2
    )
    assert partial["iterations_completed"] == [ITERATIONS, 0]


@needs_sigusr1
def test_immediate_signal_after_early_warning_still_rolls_back(tmp_path):
    partial, message = interrupt(
        "MH", signaling("MH", 12, ["SIGUSR1", "SIGTERM"]), tmp_path / "c.pkl"
    )
    assert partial["iterations_completed"] == [10]
    # the run is reported as interrupted by the signal that stopped it.
    assert partial["signal"] == "SIGTERM"
    assert "immediately" in message


@needs_sigusr1
def test_custom_interrupt_signals(tmp_path):
    partial, _ = interrupt(
        "MH",
        signaling("MH", 12, ["SIGUSR1"]),
        tmp_path / "a.pkl",
        interrupt_signals={"SIGUSR1": "immediate"},
    )
    assert partial["iterations_completed"] == [10]

    partial, _ = interrupt(
        "MH",
        signaling("MH", 12, ["SIGTERM"]),
        tmp_path / "b.pkl",
        interrupt_signals={"SIGTERM": "finish_iteration"},
    )
    assert partial["iterations_completed"] == [11]


def test_invalid_interrupt_signals():
    with pytest.raises(ValueError, match="SIGTERM"):
        run("MH", interrupt_signals={"SIGTERM": "later"})
    with pytest.raises(TypeError):
        run("MH", interrupt_signals=["SIGTERM"])


def test_unknown_signals_are_skipped():
    out = run("MH", interrupt_signals={"SIGDOESNOTEXIST": "immediate", "SIGTERM": "immediate"})
    assert len(out["chain_0"]) == ITERATIONS + 1


def test_interrupted_without_checkpoint_path(tmp_path):
    with pytest.warns(UserWarning, match="Sampling was interrupted") as record:
        partial = run("MH", signaling("MH", 12, ["SIGTERM"]), checkpoint_path=None)
    assert partial["status"] == "interrupted"
    assert partial["checkpoint_path"] is None
    assert "resume" not in str(record[0].message)
    assert os.listdir(tmp_path) == []


# --------------------------------------------------------------------------------------------
# 39. a second signal forces the stop


def test_second_signal_forces_the_stop(tmp_path, monkeypatch):
    original = sampler_module.save_checkpoint

    def slow_save(*args, **kwargs):
        # Ctrl-C again while the checkpoint is written.
        os.kill(os.getpid(), signal.SIGINT)
        signal.getsignal(signal.SIGINT)
        return original(*args, **kwargs)

    monkeypatch.setattr(sampler_module, "save_checkpoint", slow_save)
    with pytest.raises(KeyboardInterrupt, match="received again"):
        run("MH", signaling("MH", 12, ["SIGTERM"]), checkpoint_path=tmp_path / "c.pkl")
    # nothing half-written is left behind.
    assert os.listdir(tmp_path) == []


# --------------------------------------------------------------------------------------------
# 40. the handlers are restored (checked after every test, see no_interrupt_left)


def test_handlers_are_installed_while_sampling():
    before = signal.getsignal(signal.SIGTERM)
    models = [SignalingModel(identity_model, {})]
    run("MH", models)
    assert all(handler is not before for handler in models[0].handlers)
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.parametrize("on_model_failure", ["checkpoint", "raise"])
def test_handlers_are_restored_after_a_failure(tmp_path, on_model_failure):
    models = [FailingModel(identity_model, {12})]
    with pytest.raises(tda.SamplingInterrupted) if on_model_failure == "raise" else pytest.warns(UserWarning):
        run("MH", models, on_model_failure=on_model_failure, checkpoint_path=tmp_path / "c.pkl")


def test_handlers_are_restored_after_an_error():
    class BrokenModel:
        def __call__(self, theta):
            raise SystemExit("not a model failure")

    with pytest.raises(SystemExit):
        run("MH", [BrokenModel()])


# --------------------------------------------------------------------------------------------
# 41. without handling, and outside the main thread


def test_handle_signals_false_leaves_the_handlers():
    before = signal.getsignal(signal.SIGTERM)
    models = [SignalingModel(identity_model, {})]
    run("MH", models, handle_signals=False)
    assert all(handler is before for handler in models[0].handlers)


def test_resume_handle_signals_false(tmp_path):
    path = tmp_path / "c.pkl"
    interrupt("MH", signaling("MH", 12, ["SIGTERM"]), path)
    before = signal.getsignal(signal.SIGTERM)
    model = SignalingModel(identity_model, {})
    tda.resume(path, posteriors=posteriors_for("MH", [model]), handle_signals=False)
    assert all(handler is before for handler in model.handlers)


def test_sampling_in_another_thread():
    before = signal.getsignal(signal.SIGTERM)
    models = [SignalingModel(identity_model, {})]
    results, errors = [], []

    def target():
        try:
            results.append(run("MH", models))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()

    assert errors == []
    assert len(results[0]["chain_0"]) == ITERATIONS + 1
    assert all(handler is before for handler in models[0].handlers)
