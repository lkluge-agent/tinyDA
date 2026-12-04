# Graceful exit on failed model evaluations: implementation plan

Branch: `claude/charming-bardeen-ge9bv1`

## Goal

If a forward model or likelihood evaluation fails during sampling, tinyDA should:

1. stop the failing chain cleanly, at the last *complete* iteration,
2. save every chain object and all of its lists (links, acceptance flags, promoted
   links, subchain lengths, adaptive proposal state, error-model state, RNG state),
3. let the user reload the checkpoint and continue from that exact state, so that a
   resumed run gives the same samples as a run that never failed (when the failure
   was transient).

This must work for every sampling path: MH, DA and MLDA, each in sequential and
parallel (Ray) mode, with every option (`store_coarse_chain`,
`randomize_subchain_length`, `adaptive_error_model`, adaptive proposals,
`MultipleTry`, `DREAM`).

---

## 1. What the code does now

* `Posterior.create_link` (`tinyDA/posterior.py`) calls `self.model(...)` and
  `self.likelihood.loglike(...)` with no error handling, so any exception goes
  straight up through `Chain.sample` and `tinyDA.sample()`. All state is lost.
* A NaN posterior is currently treated as a **rejection**, not an error:
  `np.random.random() < nan` is `False`, and `MultipleTry` sets NaN weights to `-inf`.
* The iterations do not leave the state consistent if they are interrupted:
  * **Chain (MH)**: the only model call is before anything is appended, so a failure
    leaves the lists consistent. Only the RNG and the proposal internals (for example
    `DREAMZ.mCR`, `MultipleTry.proposal_links`) have moved on.
  * **DAChain**: `_sample_coarse` appends to `chain_coarse`, `accepted_coarse` and
    `is_coarse`, and calls `proposal.adapt()` on each of the `subchain_length` steps.
    `promoted_coarse` and `subchain_lengths` are appended *before* the fine
    evaluation. A failure during the coarse subchain or the fine evaluation therefore
    leaves the lists with different lengths and an adapted proposal.
  * **MLDAChain / MLDA**: recursive. A failure at any level leaves partial subchains
    on every coarser level (`chain`, `accepted`, `is_local`, `promoted`), an adapted
    coarsest proposal, part-updated `bias` objects, `model_diff`, the likelihood bias
    (`set_bias` changes the likelihood object, which **sequential chains share**), and
    `chain[-1]` entries replaced by `update_link`.
* Identity checks are used to keep the state consistent:
  * `promoted_link is start_link` in `DAChain.sample`, `MLDAChain.sample` and
    `MLDA.make_mlda_proposal`
  * `link.parameters is parameters` in `MLDA.align_chain`

  A checkpoint must keep object identity, or a resumed MLDA chain raises
  `StopIteration` in `align_chain`.
* Parallel mode: `RemoteChain.sample` returns `self` only on success. An exception
  comes back from `ray.get` as `RayTaskError`, and the actor's state is lost.
* Ray handles cannot be restored in a new session: `MultipleTry.posteriors` holds
  `RemotePosterior` actors, and `DREAM.archive_reference` holds the `ArchiveManager`
  actor.
* Sequential `sample()` builds the chains one at a time, so when chain *i* fails,
  chains *i+1…* do not exist yet. Their `initial_parameters` and their proposal
  copies still have to be saved.
* The constructors evaluate the initial link, so a failure can also happen there,
  before any sampling.

---

## 2. Design

### 2.1 Failure detection: `tinyDA/exceptions.py` (new)

```python
class ModelEvaluationError(RuntimeError):
    # attributes: parameters, level (optional), original exception (__cause__)

class SamplingInterrupted(Exception):
    # attributes: checkpoint_path, partial result dict, original error
```

`Posterior.create_link` and `Posterior.update_link`:

* wrap `self.model(parameters)`, `likelihood.loglike(...)` and
  `loglike_custom_bias(...)` in `try/except Exception`, and re-raise as
  `ModelEvaluationError(parameters) from e`. `KeyboardInterrupt` and `SystemExit`
  are not caught here.
* add a `nan_policy` argument to `Posterior.__init__`, either `"reject"` (default:
  same behaviour as now) or `"raise"`. With `"raise"`, a non-finite likelihood that
  is not `-inf` raises `ModelEvaluationError`. The default `"reject"` keeps the
  existing NaN behaviour, including `MultipleTry`.
* the existing `TypeError("Model output must be a numpy array!")` stays a
  `TypeError`. It is a programming error, not an evaluation failure.

### 2.2 Rolling back each iteration

Each chain class gets two private methods:

* `_snapshot()`: called at the start of every iteration
* `_rollback(snap)`: called in `except ModelEvaluationError`

The snapshot is cheap. It holds:

* the **length** of every list (`chain`, `accepted`, `chain_coarse`,
  `accepted_coarse`, `is_coarse`, `promoted_coarse`, `subchain_lengths`,
  `chain_fine`, `accepted_fine`, and per MLDA level `chain`, `accepted`, `is_local`,
  `promoted`)
* a reference to each list's **last element**, because `update_link` replaces
  `chain[-1]` on coarser levels. These are kept by reference to preserve identity.
* `copy.deepcopy` of the small mutable state:
  * the coarse or coarsest proposal
  * `bias` (Recursive/ZeroMean moments)
  * `model_diff`
  * the likelihood bias state (`bias`, `cov_bias`, `cov_inverse` of
    `AdaptiveGaussianLogLike`)
* `np.random.get_state()`

Rollback truncates every list to its saved length, puts back the last elements,
restores the proposal, bias and likelihood state, and restores the RNG. After
rollback the chain is exactly as it was after the last complete iteration.

Notes:

* With `store_coarse_chain=False`, `_sample_coarse` / `_reset_chain` replace the
  list with `[chain[-1]]`. The snapshot therefore keeps the **list object itself**
  (a shallow `list(...)` copy taken only when `store_coarse_chain=False`, since the
  list is short then), rather than relying on the length.
* Proposal deepcopy cost: `DREAMZ.Z` and `KernelMALA.Z` grow with time. Only snapshot
  the proposal when `proposal.adaptive` is set or the proposal has growing state.
  Better, add `Proposal._get_state()` / `_set_state()`, with the default being a
  deepcopy of `__dict__` minus the non-copyable entries (`posterior`, Ray handles,
  `kernel` handled recursively). DREAMZ can store `Z` by row count and truncate it
  on rollback.
* MLDA: `MLDA._snapshot()` / `_rollback()` call themselves on `self.proposal`
  (`level > 0`), so a single call on `MLDAChain` covers the whole hierarchy.
* MH `Chain`: rollback is trivial (RNG plus proposal state), but use the same
  interface.

The loop in `sample()` becomes, for all three classes:

```python
for i in pbar:
    snap = self._snapshot()
    try:
        ...existing iteration body...
    except ModelEvaluationError as e:
        self._rollback(snap)
        self.failure = e            # store exc + traceback string
        break
self.iterations_completed = len(chain_fine/chain) - 1
```

`sample()` returns normally after a failure. Whether the chain failed is
recorded on the object (`self.failed`, `self.failure`). Parallel mode needs this,
because actors must return `self` instead of raising.

### 2.3 Checkpoint contents and format: `tinyDA/checkpoint.py` (new)

```python
checkpoint = {
    "version": tinyDA.__version__,
    "sampler": "MH" | "DA" | "MLDA",
    "settings": {n_chains, iterations (target), subchain_length(s),
                 randomize_subchain_length, adaptive_error_model,
                 store_coarse_chain, force_sequential, force_progress_bar},
    "chains": [chain_obj_or_None, ...],          # None = not started yet
    "pending": [{"initial_parameters": ..., "proposal": ...}, ...],
    "failed_chain": i, "error": repr, "traceback": str,
    "rng_state": np.random.get_state(),          # global RNG (sequential)
    "dream_archive": array or None,              # contents of ArchiveManager
}
```

* Write it with a **single** `pickle.dump` call so that link identity is preserved
  across all chains and levels. Use `cloudpickle` when it is available (Ray ships
  it), and fall back to `pickle`.
* Write atomically: dump to `path + ".tmp"`, then `os.replace`.
* **Posterior not picklable** (for example a lambda, an UM-Bridge HTTP model, or
  Ray-backed objects): give each chain class `__getstate__`/`__setstate__` that
  removes `posterior*` entries the pickler cannot handle and records that they are
  missing. The checkpoint still saves, with a warning that `resume()` must be given
  `posteriors=`.
* Ray handles: `MultipleTry.__getstate__` drops `posteriors` (`RemotePosterior`
  actors). `SharedArchiveProposal.__getstate__` drops `archive_reference`, and the
  archive contents are saved separately in `dream_archive`.
* Each chain object stores its own RNG state (`_rng_state`). This is required for
  Ray actors, which each have their own process-global NumPy RNG.

Public helpers:

* `tinyDA.save_checkpoint(path, ...)` (internal use plus advanced users)
* `tinyDA.load_checkpoint(path)` returns the dict, for inspection
* `tinyDA.resume(path_or_dict, posteriors=None, iterations=None, force_sequential=None, force_progress_bar=None)`
* `tinyDA.checkpoint_to_result(path_or_dict)` returns the samples dict for the work
  done so far, usable with `to_inference_data`

### 2.4 `tinyDA.sample()` (`tinyDA/sampler.py`)

New keyword arguments, defaults chosen so existing calls behave the same unless a
failure happens:

* `checkpoint_path="tinyDA_checkpoint.pkl"`: where to write on failure
* `on_failure="checkpoint"`, one of:
  * `"checkpoint"`: save, warn and return the partial result
  * `"raise"`: save, then raise `SamplingInterrupted`
  * `"ignore"`: the old behaviour, with no saving
* optional and recommended: `checkpoint_every=None`, which saves every N iterations
  as well. A failure that is not a Python exception (the node is killed, out of
  memory, wall-time limit) never reaches the `except`. This covers it with the same
  file format.

Refactor the six `_sample_*` helpers:

* **Sequential**: build the chains one at a time as now. If chain *i* fails or its
  construction raises `ModelEvaluationError`, stop and save:
  * finished chains `0..i-1`
  * chain *i* (rolled back, or `None` if construction failed)
  * `pending` entries for chains `i+1..n-1`, from `initial_parameters[j]` and
    `proposal[j]`
* **Parallel**: `RemoteChain`, `RemoteDAChain` and `RemoteMLDAChain.sample` catch
  inside the actor (by way of 2.2), store `_rng_state`, and return `self`. The other
  chains run to completion. After `ray.get`, if any chain has `failed=True`, save
  all chains. Also catch `RayTaskError` / `RayActorError` around `ray.get` for
  failures outside the model, such as a crashed actor. Only the chains that finished
  can be saved then, so report that clearly.
* Constructor failure in parallel mode: actor creation is lazy, so the
  `ModelEvaluationError` comes out of `ray.get` wrapped. Unwrap it with
  `e.as_instanceof_cause()` / `isinstance(e.cause, ModelEvaluationError)` and treat
  that chain as not started.
* Move the result building (`_get_result_mh`, `_get_result_da`,
  `_get_result_mlda`) so that it works on a list of chain objects of different
  lengths. A partial result has a `"status": "incomplete"` key and the
  per-chain `iterations_completed`. A complete result has the same keys as now.
* `MultipleTry` inside the coarse proposal: the remote `create_link` raises in the
  `RemotePosterior` actor. The error arrives as a `RayTaskError` subclass of
  `ModelEvaluationError` (check this against the pinned Ray version). If it is not
  one, re-raise it explicitly in `MultipleTry.make_proposal` / `get_acceptance`.

### 2.5 `tinyDA.resume()`

1. Load the checkpoint and check the version and sampler type.
2. Attach posteriors:
   * if `posteriors` is given, check `len` against the levels and reassign them
     per chain (`Chain.posterior`, `DAChain.posterior_coarse/fine`, every
     `MLDA.posterior` down the hierarchy).
   * **Re-apply the likelihood bias** from the saved `bias` objects. It lives in the
     likelihood, which the user has just replaced.
   * if a posterior is missing and none is given, raise a `ValueError` that says
     what is needed.
3. Re-create the runtime resources without touching the adaptive state:
   * `MultipleTry._reconnect(posterior)` recreates the `RemotePosterior`s. It must
     **not** call `kernel.setup_proposal`, which would reset the adaptation.
   * DREAM: create a new `ArchiveManager`, refill it from `dream_archive`, then
     `link_archive` on every chain's proposal.
4. Restore the RNG: the global state for sequential mode, and per chain
   `_rng_state` in `sample()` for actors. Add an option `restore_rng=True`. Pass
   `False` to draw a different proposal when the failure is deterministic at that
   parameter.
5. Clear `failed` and `failure` on each chain. Build the `pending` chains. Run
   `iterations_target - iterations_completed` iterations on each chain
   (sequentially or in parallel; actors are re-created from the loaded chain
   objects through a new `RemoteChain.from_state`, or by passing the chain object
   to the actor constructor).
6. Return the same dict format as `sample()`. If it fails again, it writes a new
   checkpoint the same way.

To support this, the chain classes get:

* `self.iterations_target` (set by `sample()` / `resume()`)
* `self.iterations_completed` as a property computed from the fine chain length
* the `self.failed` and `self.failure` attributes

### 2.6 Smaller related edits

* `tinyDA/__init__.py`: export `ModelEvaluationError`, `SamplingInterrupted`,
  `resume`, `load_checkpoint` and `checkpoint_to_result`.
* `tinyDA/umbridge.py`: no change needed, since its exceptions are wrapped by
  `Posterior`. Optionally catch `requests` timeouts and add the server URL to the
  message.
* `ParallelChain.__init__` has an unused `randomize_subchain_length` argument. It can
  be tidied while touching that code.
* Docs: a new `docs/modules/checkpoint.rst`, a section in `sampler.rst`, a README
  snippet, and optionally a short example notebook ("Resuming a failed run").

---

## 3. Files touched

| File | Change |
|---|---|
| `tinyDA/exceptions.py` | **new**: `ModelEvaluationError`, `SamplingInterrupted` |
| `tinyDA/checkpoint.py` | **new**: save, load, `resume`, `checkpoint_to_result`, pickling helpers |
| `tinyDA/posterior.py` | wrap model and likelihood calls; `nan_policy` |
| `tinyDA/chain.py` | `_snapshot` / `_rollback`, try/except in `sample`, failure attributes, `__getstate__` |
| `tinyDA/proposal.py` | `MLDA._snapshot/_rollback` (recursive); `Proposal._get_state/_set_state`; DREAMZ/KernelMALA archive truncation; `SharedArchiveProposal.__getstate__` |
| `tinyDA/ray.py` | Remote* catch and return state; parallel failure collection; `MultipleTry.__getstate__` / `_reconnect`; `ArchiveManager.set_archive` |
| `tinyDA/sampler.py` | new kwargs; per-chain failure handling in the six helpers; partial results |
| `tinyDA/__init__.py` | exports |
| `docs/…`, `README.md` | documentation |
| `tests/test_checkpoint.py` | **new**: see below |

---

## 4. Tests (`tests/test_checkpoint.py`, plus small additions to existing files)

### Test fixtures (defined at module level so they can be pickled)

* `FailingModel(base, fail_on_calls={k})`: counts calls and raises `RuntimeError`
  on the listed call numbers. `fail_on_calls` can be cleared after loading to
  simulate a transient failure. A failing call must not use the RNG.
* `NaNModel`: returns output that produces a NaN likelihood on call *k*.
* `fail_if(predicate)` model: fails for given parameter regions.
* Helper `assert_consistent(chain)`: checks list lengths per chain type.
  * MH: `len(chain) == len(accepted)`
  * DA:
    * `len(chain_fine) == len(accepted_fine) == len(promoted_coarse)`
    * `len(subchain_lengths) == len(chain_fine) - 1`
    * `len(accepted_coarse) == len(is_coarse)`
    * when coarse is stored: `len(chain_coarse) == len(is_coarse)`
  * MLDA, per level:
    * `len(chain) == len(accepted) == len(is_local)`
    * the promoted counts match
    * `chain[-1].parameters is` the finer level's `chain[-1].parameters`
* Helper `chains_equal(a, b)`: element-wise `np.array_equal` of parameters,
  posteriors and acceptance flags, over all levels.

### A. Detecting failures (`Posterior`)

1. `create_link` raises `ModelEvaluationError`, with the original exception as
   `__cause__` and `.parameters` set.
2. A likelihood exception is wrapped the same way, and so is `update_link` /
   `loglike_custom_bias`.
3. `nan_policy="reject"` (default) returns a link with NaN posterior, as now.
   `nan_policy="raise"` raises. A `-inf` likelihood never raises.
4. A model output that is not an array still raises `TypeError`.

### B. Rollback consistency (unit level, on chain objects directly)

Parametrize the failure call index so that it lands:

* MH: on the first iteration, and in the middle of the run
* DA: in the middle of the coarse subchain (step 1 and step `subchain_length`), and
  at the fine evaluation. Also the state-dependent AEM path (`update_link` with a
  custom bias).
* MLDA (3 levels): at the coarsest level mid-subchain, at the middle level, and at
  the finest level

For each case, check that:

5. `sample()` returns without raising and `failed is True`, `failure` is set, and
   `iterations_completed` is correct.
6. `assert_consistent(chain)` passes.
7. The state equals a deepcopy taken after the last good iteration: the proposal
   (`t`, `k`, `C`, `scaling`, DREAMZ `Z.shape`), `bias.get_mu()/get_sigma()`, the
   likelihood `bias`/`cov_bias`, and `np.random.get_state()`.
8. Run with every combination of `store_coarse_chain` ∈ {True, False},
   `randomize_subchain_length` ∈ {True, False} (where valid), and
   `adaptive_error_model` ∈ {None, "state-independent", "state-dependent" (DA)}.
9. Failure while building a chain (initial link) raises `ModelEvaluationError`
   from the constructor. Nothing is half-built.

### C. Saving and loading

10. A checkpoint file is written to `tmp_path`. `load_checkpoint` returns all keys,
    and the lists match the in-memory chain.
11. **Identity is kept** after loading:
    * DA: `promoted_coarse[-1] is chain_coarse[...]` where relevant
    * MLDA: `align_chain` works. Call one more iteration on the loaded object
      without `StopIteration`.
12. The write is atomic: no `.tmp` file is left behind, and an existing checkpoint
    is replaced.
13. A model that cannot be pickled (lambda): the checkpoint is still written with a
    warning. `resume()` without `posteriors` raises a `ValueError` with a clear
    message, and with `posteriors` it works.
14. `checkpoint_to_result` gives a dict accepted by `to_inference_data` (incomplete
    chains are trimmed to the shortest, or each is reported with its own length).

### D. Resuming exactly (the main guarantee)

15. For each of MH / DA / MLDA × the option combinations above × the proposals
    {GaussianRandomWalk(adaptive), AdaptiveMetropolis, CrankNicolson, MALA,
    DREAMZ}:
    * seed the RNG and run an uninterrupted reference for N iterations
    * reseed, run with `FailingModel` failing at call *k*, and get the checkpoint
    * `resume` with the failure removed
    * check that `chains_equal(resumed, reference)` holds on all levels
16. `resume(restore_rng=False)` still finishes the target number of iterations, and
    the chains differ from the reference after the failure point.
17. Resuming a chain that fails again writes a new checkpoint. A second resume
    finishes, and it still matches the reference.
18. Resuming a checkpoint that is already complete returns the result without
    sampling (the model is not called).

### E. `tinyDA.sample()` level (sequential)

19. `n_chains=2`, `force_sequential=True`, failure in chain 0 (chain 1 not started):
    the checkpoint has `chains[1] is None` and the pending entry. After resume, the
    output passes `validate_sample_dict*` from `test_sampler.py` with the full
    iteration count.
20. The same with failure in chain 1 (chain 0 complete). Chain 0 is not sampled
    again (count model calls).
21. `on_failure="raise"` raises `SamplingInterrupted` with `checkpoint_path` and a
    partial result. `on_failure="checkpoint"` warns and returns
    `status == "incomplete"`. `on_failure="ignore"` passes the original exception
    through.
22. No failure: no checkpoint file is written, and the result dict has exactly the
    same keys as before (regression guard). All existing tests still pass.
23. Optional `checkpoint_every`: the file appears after N iterations and can be
    resumed.

### F. Parallel mode (`pytest.importorskip("ray")`)

24. MH / DA / MLDA with `n_chains=2`, one chain failing: the other chain finishes,
    the checkpoint holds both, and resume (parallel and `force_sequential`)
    finishes. Each actor's RNG state is restored, so the result is the same as an
    uninterrupted parallel run with seeded actors. This needs seeding per chain, see
    open question 4.
25. A failure in an actor constructor is treated as a chain that has not started.
26. `MultipleTry` coarse proposal: a failure inside a `RemotePosterior` is caught.
    After resume, the `RemotePosterior`s are recreated and the kernel adaptation
    state is kept (`kernel.t`, `kernel.scaling` unchanged).
27. `DREAM` with a shared archive: the archive contents are saved and restored to a
    new `ArchiveManager`, and every chain's proposal is linked to it again.

---

## 5. Order of implementation (suggested commits)

1. `exceptions.py` + `Posterior` wrapping + tests A.
2. `_snapshot`/`_rollback` for `Chain`, `DAChain`, `MLDA`/`MLDAChain`, proposal
   state helpers + tests B.
3. `checkpoint.py` save/load + pickling hooks + tests C.
4. `resume()` for sequential MH/DA/MLDA + tests D, E.
5. Ray: remote failure capture, `MultipleTry` / `DREAM` reconnect + tests F.
6. `checkpoint_every` (optional), docs, README, example notebook.

---

## 6. Open decisions

1. **Default `on_failure`**: return a partial result with a warning (recommended,
   it is the "graceful" behaviour), or raise `SamplingInterrupted` after saving?
2. **NaN likelihood**: keep treating it as a rejection by default (recommended, for
   backward compatibility and `MultipleTry`), or make it a failure?
3. **Parallel mode**: let the healthy chains finish (recommended), or stop all
   actors as soon as one fails?
4. **Per-chain seeding**: exact replay in parallel needs each actor's RNG to be
   seeded in a known way. Should a `seed` argument be added to `sample()` (for
   example a `SeedSequence` spawned per chain)? Without it, exact replay can only be
   guaranteed for sequential runs. Parallel runs would only resume
   *from* the exact state.
5. **Periodic checkpointing** (`checkpoint_every`): include it in this branch? It is
   the only protection against hard kills (wall time, out of memory).
