"""Tests for stopping, saving and resuming tinyDA.sample() (tests D and E of
the plan in misc/graceful_exit_plan.md). The main guarantee: a run that
stops because a model evaluation failed, and is resumed, gives the same
result as a run that never stopped."""

import os

import numpy as np
import pytest

import tinyDA as tda
from tinyDA.exceptions import ModelEvaluationError, ConsecutiveFailuresError

from failing_models import CopyingModel, FailingModel, UnpicklableModel, identity_model
from chain_helpers import PROPOSALS, base_models, make_posteriors
from test_sampler import validate_sample_dict

KINDS = ["MH", "DA", "MLDA"]
AEM = {"MH": None, "DA": "state-independent", "MLDA": "state-independent"}
SUBCHAIN = {"MH": 1, "DA": 3, "MLDA": [3, 2]}
SEED = 2024
ITERATIONS = 30


def posteriors_for(kind, models=None):
    posteriors = make_posteriors(models or base_models(kind), AEM[kind])
    return posteriors if kind != "MH" else posteriors[0]


def run(kind, models=None, proposal="grw", iterations=ITERATIONS, **options):
    options.setdefault("initial_parameters", np.zeros(2))
    options.setdefault("seed", SEED)
    return tda.sample(
        posteriors_for(kind, models),
        PROPOSALS[proposal](),
        iterations,
        subchain_length=SUBCHAIN[kind],
        adaptive_error_model=AEM[kind],
        force_sequential=True,
        **options,
    )


def failing(kind, level, calls):
    models = base_models(kind)
    models[level] = FailingModel(models[level], calls)
    return models


def stop_with_checkpoint(kind, models, path, **options):
    with pytest.warns(UserWarning, match="Sampling stopped"):
        partial = run(
            kind, models, on_model_failure="checkpoint", checkpoint_path=path, **options
        )
    assert partial["status"] == "incomplete"
    assert os.path.exists(path)
    return partial


def links(chain):
    return [(link.parameters.tolist(), float(link.posterior)) for link in chain]


def assert_same_result(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], list) and a[key] and hasattr(a[key][0], "parameters"):
            assert links(a[key]) == links(b[key]), key
        elif key == "failed_evaluations":
            assert {i: len(f) for i, f in a[key].items()} == {
                i: len(f) for i, f in b[key].items()
            }
        else:
            assert a[key] == b[key], key


def finest_key(kind, i=0):
    return {"MH": "chain_{}", "DA": "chain_fine_{}", "MLDA": "chain_l2_{}"}[kind].format(i)


# --------------------------------------------------------------------------------------------
# D. resuming exactly


def _cases():
    cases = []
    for kind in KINDS:
        for proposal in sorted(PROPOSALS):
            # adaptive pCN can scale beyond 1 with a coarse level here, and
            # KernelMALA's kernel fit is singular on these short coarse
            # chains: problems of the proposals, not of resuming.
            if kind != "MH" and proposal in ("pcn", "kmala"):
                continue
            cases.append((kind, proposal))
    return cases


@pytest.mark.parametrize("kind, proposal", _cases())
def test_resume_gives_the_uninterrupted_result(tmp_path, kind, proposal):
    reference = run(kind, proposal=proposal)

    # the finest model fails once, part way.
    path = tmp_path / "checkpoint.pkl"
    finest = len(base_models(kind)) - 1
    partial = stop_with_checkpoint(kind, failing(kind, finest, {12}), path, proposal=proposal)
    assert 0 < min(partial["iterations_completed"]) < ITERATIONS

    # resume with the posteriors given again (the model is fixed).
    resumed = tda.resume(path, posteriors=posteriors_for(kind))
    assert_same_result(resumed, reference)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("given", [True, False])
def test_resume_after_coarse_failure(tmp_path, kind, given):
    """A failure on the coarsest level; resumed with the saved posteriors
    (the saved model has passed its failing call) or with new ones."""
    reference = run(kind)

    path = tmp_path / "checkpoint.pkl"
    stop_with_checkpoint(kind, failing(kind, 0, {25}), path)
    resumed = tda.resume(path, posteriors=posteriors_for(kind) if given else None)
    assert_same_result(resumed, reference)


@pytest.mark.parametrize("kind", ["DA", "MLDA"])
@pytest.mark.parametrize("options", [
    {"store_coarse_chain": False},
    {"randomize_subchain_length": True},
])
def test_resume_with_options(tmp_path, kind, options):
    reference = run(kind, **options)
    path = tmp_path / "checkpoint.pkl"
    stop_with_checkpoint(kind, failing(kind, len(base_models(kind)) - 1, {9}), path, **options)
    resumed = tda.resume(path, posteriors=posteriors_for(kind))
    assert_same_result(resumed, reference)


def test_resume_with_state_dependent_error_model(tmp_path):
    def run_sd(models=None, **options):
        return tda.sample(
            make_posteriors(models or base_models("DA"), "state-dependent"),
            PROPOSALS["grw"](),
            ITERATIONS,
            initial_parameters=np.zeros(2),
            seed=SEED,
            adaptive_error_model="state-dependent",
            force_sequential=True,
            **options,
        )

    reference = run_sd()
    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning, match="Sampling stopped"):
        run_sd(failing("DA", 1, {8}), on_model_failure="checkpoint", checkpoint_path=path)
    resumed = tda.resume(path, posteriors=make_posteriors(base_models("DA"), "state-dependent"))
    assert_same_result(resumed, reference)


# 16.
@pytest.mark.parametrize("kind", KINDS)
def test_resume_with_new_streams(tmp_path, kind):
    reference = run(kind)
    path = tmp_path / "checkpoint.pkl"
    partial = stop_with_checkpoint(kind, failing(kind, 0, {20}), path)
    done = partial["iterations_completed"][0]

    resumed = tda.resume(path, posteriors=posteriors_for(kind), restore_rng=False, seed=1)
    key = finest_key(kind)
    assert len(resumed[key]) == ITERATIONS + 1
    # the same up to the failure, different afterwards.
    assert links(resumed[key][: done + 1]) == links(reference[key][: done + 1])
    assert links(resumed[key]) != links(reference[key])

    # reproducible with the same seed.
    again = tda.resume(path, posteriors=posteriors_for(kind), restore_rng=False, seed=1)
    assert_same_result(again, resumed)


# 17.
@pytest.mark.parametrize("kind", KINDS)
def test_resume_that_fails_again(tmp_path, kind):
    reference = run(kind)
    path = tmp_path / "checkpoint.pkl"
    first = stop_with_checkpoint(kind, failing(kind, 0, {10}), path)

    # the new model fails as well, later.
    with pytest.warns(UserWarning, match="Sampling stopped"):
        second = tda.resume(path, posteriors=posteriors_for(kind, failing(kind, 0, {15})))
    assert second["status"] == "incomplete"
    assert second["checkpoint_path"] == str(path)
    assert (
        first["iterations_completed"][0]
        < second["iterations_completed"][0]
        < ITERATIONS
    )

    resumed = tda.resume(path, posteriors=posteriors_for(kind))
    assert_same_result(resumed, reference)


# 18.
def test_resume_complete_checkpoint_does_not_sample(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    reference = run("MH", checkpoint_path=path, checkpoint_interval=1e9)
    assert os.path.exists(path)
    assert tda.checkpoint_to_result(path)["status"] == "complete"

    model = FailingModel(identity_model, ())
    resumed = tda.resume(path, posteriors=posteriors_for("MH", [model]))
    assert model.calls == 0
    assert_same_result(resumed, reference)


def test_resume_to_more_iterations(tmp_path):
    reference = run("DA", iterations=40)
    path = tmp_path / "checkpoint.pkl"
    run("DA", checkpoint_path=path, checkpoint_interval=1e9)
    resumed = tda.resume(path, posteriors=posteriors_for("DA"), iterations=40)
    assert_same_result(resumed, reference)


# --------------------------------------------------------------------------------------------
# E. tinyDA.sample() level


# 19.
@pytest.mark.parametrize("kind", KINDS)
def test_failure_in_first_chain_leaves_second_pending(tmp_path, kind):
    reference = run(kind, n_chains=2)
    path = tmp_path / "checkpoint.pkl"
    # the models are shared by the chains, so call 12 is in chain 0.
    partial = stop_with_checkpoint(kind, failing(kind, 0, {12}), path, n_chains=2)
    assert partial["chain_indices"] == [0]
    assert partial["iterations_completed"][1] == 0

    checkpoint = tda.load_checkpoint(path)
    assert checkpoint["chains"][1] is None
    assert [entry["chain"] for entry in checkpoint["pending"]] == [1]
    assert checkpoint["failed_chain"] == 0
    assert "simulated model crash" in checkpoint["traceback"]

    resumed = tda.resume(path, posteriors=posteriors_for(kind))
    assert resumed["n_chains"] == 2
    assert resumed["iterations"] == ITERATIONS + 1
    for i in (0, 1):
        assert len(resumed[finest_key(kind, i)]) == ITERATIONS + 1
    assert_same_result(resumed, reference)


# 20.
def test_failure_in_second_chain_does_not_resample_the_first(tmp_path):
    reference = run("MH", n_chains=2)
    path = tmp_path / "checkpoint.pkl"
    # chain 0 makes 31 calls (the initial point and 30 iterations).
    partial = stop_with_checkpoint("MH", failing("MH", 0, {40}), path, n_chains=2)
    assert partial["iterations_completed"][0] == ITERATIONS
    done = partial["iterations_completed"][1]
    assert 0 < done < ITERATIONS

    model = FailingModel(identity_model, ())
    resumed = tda.resume(path, posteriors=posteriors_for("MH", [model]))
    assert model.calls == ITERATIONS - done
    assert_same_result(resumed, reference)


def test_failure_at_the_initial_point(tmp_path):
    """The model fails at the given initial parameters: the chain is not
    started, and is built when resuming."""
    reference = run("DA")
    path = tmp_path / "checkpoint.pkl"
    partial = stop_with_checkpoint("DA", failing("DA", 1, {1}), path)
    assert partial["n_chains"] == 0
    assert partial["iterations_completed"] == [0]

    resumed = tda.resume(path, posteriors=posteriors_for("DA"))
    assert_same_result(resumed, reference)


# 21.
def test_raise_mode(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    with pytest.raises(tda.SamplingInterrupted) as excinfo:
        run("MH", failing("MH", 0, {12}), on_model_failure="raise", checkpoint_path=path)

    error = excinfo.value
    assert error.checkpoint_path == str(path)
    assert os.path.exists(path)
    assert isinstance(error.__cause__, ModelEvaluationError)
    assert error.result["status"] == "incomplete"
    assert error.result["iterations_completed"] == [10]
    assert len(error.result["chain_0"]) == 11
    assert "tinyDA.resume" in str(error)

    assert_same_result(tda.resume(path, posteriors=posteriors_for("MH")), run("MH"))


def test_checkpoint_mode_result(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    partial = stop_with_checkpoint("MH", failing("MH", 0, {12}), path)
    assert partial["checkpoint_path"] == str(path)
    assert isinstance(partial["error"], ModelEvaluationError)
    assert partial["iterations_target"] == ITERATIONS
    assert partial["seed"] == run("MH")["seed"]


def test_consecutive_failures_stop_and_save(tmp_path):
    """In reject mode, too many failures in a row stop and save as in
    checkpoint mode."""
    path = tmp_path / "checkpoint.pkl"
    models = failing("MH", 0, {10, 11, 12})
    with pytest.warns(UserWarning, match="ConsecutiveFailuresError"):
        partial = run("MH", models, checkpoint_path=path)
    assert partial["status"] == "incomplete"
    assert isinstance(partial["error"], ConsecutiveFailuresError)

    # the count starts again from 0 when resuming.
    # (without the reset, the two failures rejected before the stop and the
    # two new ones would stop it again.)
    resumed = tda.resume(path, posteriors=posteriors_for("MH", failing("MH", 0, {1, 2})))
    validate_sample_dict(resumed, "MH", 1, ITERATIONS)
    assert len(resumed["failed_evaluations"][0]) == 2 + 2


def test_checkpoint_in_working_directory_by_default(tmp_path):
    # the tests run in tmp_path, see conftest.py.
    with pytest.warns(UserWarning):
        run("MH", failing("MH", 0, {5}), on_model_failure="checkpoint")
    assert os.path.exists(tmp_path / "tinyDA_checkpoint.pkl")

    # tinyDA.resume() saves to the file it resumes by default.
    with pytest.warns(UserWarning):
        second = tda.resume("tinyDA_checkpoint.pkl", posteriors=posteriors_for("MH", failing("MH", 0, {3})))
    assert second["checkpoint_path"] == "tinyDA_checkpoint.pkl"


def test_no_checkpoint_path(tmp_path):
    with pytest.warns(UserWarning, match="Sampling stopped") as record:
        partial = run("MH", failing("MH", 0, {5}), on_model_failure="checkpoint", checkpoint_path=None)
    assert partial["checkpoint_path"] is None
    assert "resume" not in str(record[0].message)
    assert os.listdir(tmp_path) == []


# 22.
@pytest.mark.parametrize("kind", KINDS)
def test_no_failure_writes_nothing_and_keeps_the_output(tmp_path, kind):
    out = run(kind, n_chains=2)
    assert os.listdir(tmp_path) == []

    expected = {"sampler", "n_chains", "iterations", "failed_evaluations", "seed"}
    if kind == "MH":
        expected |= {"chain_0", "chain_1"}
    elif kind == "DA":
        expected |= {"subchain_length"}
        expected |= {"chain_{}_{}".format(k, i) for k in ("coarse", "fine", "promoted_coarse") for i in (0, 1)}
    else:
        expected |= {"levels", "subchain_lengths", "randomize_subchain_length"}
        expected |= {"chain_l{}_{}".format(l, i) for l in range(3) for i in (0, 1)}
        expected |= {"promoted_l{}_{}".format(l, i) for l in range(2) for i in (0, 1)}
    assert set(out) == expected


def test_sample_rejects_invalid_checkpoint_options():
    with pytest.raises(ValueError):
        run("MH", checkpoint_interval=-1)
    with pytest.raises(ValueError):
        run("MH", on_model_failure="stop")


# 23.
@pytest.mark.parametrize("kind", KINDS)
def test_periodic_checkpoint(tmp_path, kind):
    """With checkpoint_interval=0, the state is saved after every iteration.
    A copy of the file taken part way, as if the process had been killed
    then, resumes to the uninterrupted result."""
    reference = run(kind)

    path = tmp_path / "checkpoint.pkl"
    killed = tmp_path / "killed.pkl"
    models = base_models(kind)
    models[0] = CopyingModel(models[0], {30}, path, killed)
    out = run(kind, models, checkpoint_path=path, checkpoint_interval=0)
    assert models[0].copied == [30]
    assert_same_result(out, reference)

    partial = tda.checkpoint_to_result(killed)
    assert partial["status"] == "incomplete"
    assert 0 < partial["iterations_completed"][0] < ITERATIONS

    resumed = tda.resume(killed, posteriors=posteriors_for(kind))
    assert_same_result(resumed, reference)

    # the final checkpoint is complete.
    assert tda.checkpoint_to_result(path)["status"] == "complete"


def test_periodic_checkpoint_waits_for_the_interval(tmp_path, monkeypatch):
    """The state is saved when the interval has passed, not every iteration."""
    import tinyDA.sampler as sampler

    saves = []
    original = sampler._SequentialRun.save

    def counting_save(self, *args, **kwargs):
        saves.append(sampler.iterations_completed(self.chains[0]) if self.chains[0] else 0)
        return original(self, *args, **kwargs)

    clock = iter(np.arange(0.0, 1000.0, 1.0))
    monkeypatch.setattr(sampler._SequentialRun, "save", counting_save)
    monkeypatch.setattr(sampler.time, "monotonic", lambda: float(next(clock)))

    run("MH", checkpoint_path=tmp_path / "c.pkl", checkpoint_interval=10)
    # one tick per iteration (and one at the start): every 10 iterations,
    # and once at the end.
    assert saves == [10, 20, 30, 30]


# --------------------------------------------------------------------------------------------
# resume() arguments


def test_resume_needs_missing_posteriors(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    models = failing("MH", 0, {12})
    models[0] = UnpicklableModel(models[0])
    with pytest.warns(UserWarning):
        run("MH", models, on_model_failure="checkpoint", checkpoint_path=path)

    with pytest.raises(ValueError, match="Pass all posteriors"):
        tda.resume(path)
    resumed = tda.resume(path, posteriors=posteriors_for("MH"))
    assert_same_result(resumed, run("MH"))


def test_resume_changes_failure_handling(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    stop_with_checkpoint("MH", failing("MH", 0, {12}), path)

    # now the failures are rejected.
    resumed = tda.resume(
        path, posteriors=posteriors_for("MH", failing("MH", 0, {2})), on_model_failure="reject"
    )
    validate_sample_dict(resumed, "MH", 1, ITERATIONS)
    assert len(resumed["failed_evaluations"][0]) == 1

    with pytest.raises(ValueError):
        tda.resume(path, on_model_failure="skip")


def test_resume_from_loaded_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    stop_with_checkpoint("MH", failing("MH", 0, {12}), path)
    checkpoint = tda.load_checkpoint(path, posteriors=[posteriors_for("MH")])
    resumed = tda.resume(checkpoint, checkpoint_path=None)
    assert_same_result(resumed, run("MH"))

    with pytest.raises(ValueError, match="pass the path"):
        tda.resume(checkpoint, posteriors=posteriors_for("MH"))


def test_resume_multiple_try_is_not_supported_yet(tmp_path):
    pytest.importorskip("ray")
    from tinyDA.ray import MultipleTry

    path = tmp_path / "checkpoint.pkl"
    with pytest.warns(UserWarning):
        tda.sample(
            posteriors_for("MH", failing("MH", 0, {12})),
            MultipleTry(PROPOSALS["grw"](), 2),
            ITERATIONS,
            initial_parameters=np.zeros(2),
            on_model_failure="checkpoint",
            checkpoint_path=path,
        )
    with pytest.raises(NotImplementedError, match="MultipleTry"):
        tda.resume(path)
