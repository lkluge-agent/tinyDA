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
* a NaN likelihood or posterior also counts as a failed evaluation. With the
  default `on_model_failure="reject"` the result is the same as now (NaN already
  ends up rejected, and `MultipleTry` already maps it to `-inf`), but it is now
  recorded. A `-inf` likelihood is a valid value and never counts as a failure.
* a model that returns **nothing** (`None`, or a tuple whose output is `None`)
  raises `ModelEvaluationError`, not the current `TypeError`. This is the usual
  symptom when an external code crashes or times out and its output files cannot
  be read. Any other output that is not an array still raises `TypeError`, since
  that is a programming error.
* timeouts: tinyDA does not kill the model itself, because a Python thread cannot
  be stopped and running every evaluation in a separate process would cost too
  much. The model wrapper should enforce its own limit (for example
  `subprocess.run(..., timeout=...)`) and then raise or return `None`. Both count as
  a failed evaluation. Document this pattern, with an example wrapper for an
  external code that writes its output to files.

How a failed evaluation is then handled is chosen by `on_model_failure` (see
2.7): either reject it or stop and save a checkpoint.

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
    "seed_entropy": ...,                         # root SeedSequence entropy (2.9)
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
* Each chain object stores its own RNG state (`_rng_state`, see 2.9). There is no
  global RNG state in the checkpoint any more.

Public helpers:

* `tinyDA.save_checkpoint(path, ...)` (internal use plus advanced users)
* `tinyDA.load_checkpoint(path)` returns the dict, for inspection
* `tinyDA.resume(path_or_dict, posteriors=None, iterations=None, force_sequential=None, force_progress_bar=None)`
* `tinyDA.checkpoint_to_result(path_or_dict)` returns the samples dict for the work
  done so far, usable with `to_inference_data`

### 2.4 `tinyDA.sample()` (`tinyDA/sampler.py`)

New keyword arguments, defaults chosen so existing calls behave the same unless a
failure or interruption happens:

* `on_model_failure`, one of:
  * `"reject"` (default): treat the failed evaluation as a rejected proposal (see 2.7)
  * `"checkpoint"`: stop, save, warn and return the partial result
  * `"raise"`: stop, save, then raise `SamplingInterrupted`
* `max_consecutive_failures=3` (only with `"reject"`): after this many failed
  evaluations in a row, assume the model or the cluster is broken rather than the
  parameters, and switch to `"checkpoint"` behaviour.
  * Only failed evaluations count. Ordinary Metropolis rejections are not
    failures.
  * Any successful evaluation, accepted or rejected, resets the counter.
  * The counter is per chain and covers all of its levels (coarse and fine model
    runs both count).
  * It is saved in the checkpoint, and resets to 0 on resume.
  * `None` disables the switch.
* `checkpoint_path="tinyDA_checkpoint.pkl"`: where checkpoints are written
* `checkpoint_interval=None` (**off by default**): save automatically every so many
  seconds, for example `1800`. A time interval fits better than an iteration count when one evaluation
  can take minutes. This is the only protection against a hard kill (`SIGKILL`
  after the wall-time grace period, out of memory, node failure), which Python
  never gets to see.
* `handle_signals=True`: catch interruptions and exit gracefully (see 2.8)
* `seed=None`: seed each chain separately (see 2.9)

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
4. Restore each chain's `_rng_state` (2.9). Add an option `restore_rng=True`. Pass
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

### 2.7 Failed evaluations as rejections (`on_model_failure="reject"`)

This fits models (for example in astrophysics) that sometimes crash or time out,
where treating those parameters as extremely unlikely is acceptable.

* `Posterior.create_link` always raises `ModelEvaluationError` (done in step 1). The
  **chain loops** catch it and put a `FailedLink` in place of the proposal link
  (`FailedLink.from_error`). This is a `Link` subclass with `failed=True`,
  `likelihood = posterior = -inf`, `model_output=None`, the error text and a reason
  code. Catching in the chains rather than in `Posterior` also covers model
  evaluations made *inside proposals*: MALA's finite-difference gradient calls
  `posterior.logpdf`, and `MultipleTry` evaluates its candidates remotely. A failure
  there rejects the proposal.
* The chain loops (`Chain`, `DAChain._sample_coarse`, the DA fine step,
  `MLDAChain.sample`, `MLDA.make_mlda_proposal` and `make_base_proposal`) check
  `proposal_link.failed` first and set `alpha = 0` without calling
  `get_acceptance`. This matters because MALA gradients, the state-dependent AEM
  and similar code would otherwise touch `model_output=None`. Still draw the
  uniform random number, so that the random-number stream does not depend on
  failures.
* A failed link can never be accepted, so it never becomes `chain[-1]`, and the
  adaptive error model updates (which use `chain[-1].model_output`) never see it.
  `MultipleTry` already maps `-inf` weights correctly.
* Bookkeeping: each chain keeps `failed_evaluations`, a list of
  `(iteration, level, parameters, error, runtime)`. This goes into the result
  dict (`"failed_evaluations_<i>"`) and the checkpoint, and the progress bar shows a
  failure counter. The user can then see where in parameter space the model fails.
* **Initial point**: a failed initial evaluation cannot be rejected. If the
  starting point was drawn from the prior, draw again (up to `max_initial_draws=10`).
  If the user supplied it, raise `ModelEvaluationError` with a clear message.
* **Statistical caveat** (document it): rejecting failures means sampling
  pi(theta) x P(model succeeds | theta).
  * If failures are tied to a parameter region (non-physical or unstable
    parameters), that is a restriction of the posterior to the region where the
    model works. This is usually what is wanted.
  * If failures are random and *independent* of theta (for example file-system
    glitches), the target stays exact: they only make the chain stickier.
  * If the failure probability *depends* on theta (for example parameter regions
    where runtimes come close to the time limit), the posterior is biased away from
    those regions. `failed_evaluations` lets the user check for this.

### 2.8 Graceful exit on interruption

Cover:

* Ctrl-C (`SIGINT`)
* the scheduler's `SIGTERM`: SLURM sends `SIGTERM` at the wall-time limit, then
  `SIGKILL` after `KillWait`, which is often only 30 s
* `SIGUSR1` as an early warning, for example `#SBATCH --signal=B:USR1@600`
  (**caught by default**)

Design:

* `sample()` / `resume()` install handlers only while sampling, only in the main
  thread, and restore the previous handlers afterwards (context manager
  `_GracefulInterrupt`).
* Each signal has its own behaviour, set with
  `interrupt_signals={"SIGINT": "immediate", "SIGTERM": "immediate", "SIGUSR1": "finish_iteration"}`
  (this is the default). A signal that the platform does not have, such as
  `SIGUSR1` on Windows, is skipped silently.
* **`"immediate"`** (`SIGINT`, `SIGTERM`): the handler raises an internal
  `_Interrupted` exception straight away. The chain loops catch it like `ModelEvaluationError`, roll back to
  the last complete iteration (2.2), save, and return a partial result with
  `"status": "interrupted"`. Rolling back immediately is the only option that fits
  a 30 s grace period when one model run takes longer than that.
* **`"finish_iteration"`** (`SIGUSR1`): the handler only sets a flag. Every chain
  loop checks it at the iteration boundary, saves and returns
  `"status": "interrupted"`. No model run is thrown away.
  * If an `"immediate"` signal comes after `SIGUSR1` (the scheduler's `SIGTERM`
    because the iteration took too long), it still rolls back immediately.
  * In sequential mode, chains that have not started are not started. They go into
    `pending`.
  * In parallel mode, the driver passes it on to the actors as `request_stop()`.
* SLURM detail for the docs: `B:` sends the signal only to the batch shell. If
  Python is started directly in the batch script, start it with `exec python ...`
  so that it *is* that process. Under `srun`, use `--signal=USR1@600` without `B:`.
  The early warning does not reach the external model processes, so they finish
  normally.
* Catching `SIGUSR1` by default changes what happens when a user sends it: before,
  the process was killed; now it saves and exits. Mention this in the changelog.
* **The interrupted model run is not a failure.** The signal usually also reaches
  the external model process (same process group), which then dies and makes the
  wrapper raise or return `None`. If the interrupt flag is set, a
  `ModelEvaluationError` is treated as part of the interruption: it is rolled back,
  not rejected and not recorded in `failed_evaluations`.
* A second signal restores the default handler and re-raises, so the user can
  still force-quit.
* The final save must be fast. Pickling is the main cost, so write directly (no
  `.bak` rotation) on interruption, and document that `store_coarse_chain=False`
  makes checkpoints much smaller.
* **Ray (parallel mode)**: a signal reaches the driver, and usually the workers too,
  so this is best effort. Plan:
  * make the remote chain actors threaded (`max_concurrency=2`) with
    `request_stop()` and `get_chain()` methods
  * on a signal, the driver calls `request_stop()` on every actor
  * each actor stops at its next iteration boundary, or rolls back
  * the driver collects the states with a short timeout and saves them
  * if workers are already gone, fall back to the latest periodic checkpoint
    (`checkpoint_interval`), so periodic checkpointing is strongly recommended for
    parallel runs on a cluster
  * periodic checkpoints in parallel mode use the same `get_chain()` call while the
    actor keeps sampling. This is safe because the snapshot is taken at an
    iteration boundary under a lock.

### 2.9 Seeding per chain

Every random draw in tinyDA goes through the legacy global `np.random`:

* proposals
* the Metropolis uniform draws
* random subchain lengths
* `prior.rvs()` for the initial points
* DREAMZ's initial archive

Moving all of that to `np.random.Generator` objects would touch every proposal and
change every random stream. Instead, each chain gets its **own state for the
global RNG**, which is swapped in while that chain runs:

* `sample(..., seed=None)`:
  `root = np.random.SeedSequence(seed)`, then `children = root.spawn(n_chains)`.
  Chain *i* starts from
  `np.random.RandomState(MT19937(children[i])).get_state()`.
* With `seed=None`, the root entropy is drawn **from the global `np.random`**. A
  user who calls `np.random.seed(x)` before `sample()` therefore still gets a
  reproducible run, as now. `root.entropy` is stored in the result dict
  (`"seed"`) and in the checkpoint, so any run can be reproduced afterwards.
* A context manager `_chain_rng(chain)` saves the global state, sets
  `chain._rng_state`, and on exit writes the chain's state back and restores the
  global one. It is used:
  * **sequentially**, around building chain *i* and around its `sample()`. Chains
    no longer use one shared stream one after another; each has its own stream.
  * **in parallel**, once at actor construction. Each actor has its own process, so
    the state stays in place, and `get_chain()` / failure capture records
    `_rng_state`.
* The initial points are drawn inside each chain's context, not up front in
  `sample()`. The draws in a chain's constructor (prior draw, DREAMZ archive,
  `setup_proposal`) therefore belong to that chain's stream.
* Result: **the same seed gives identical chains in sequential and parallel mode,
  for any `n_chains` split**. A resumed run reproduces an uninterrupted run in
  both modes.
* The rollback in 2.2 restores `np.random.get_state()` at the start of the
  iteration, which is the chain's own stream while the chain is running. A
  separate global copy is no longer needed.
* Not covered:
  * priors created with their own `random_state` (they keep using it, which is the
    user's choice)
  * randomness inside the user's model
  * `MultipleTry`'s `RemotePosterior` actors only evaluate the model, so they do
    not affect the stream
* Note for users: setting `seed` changes the random streams compared with the
  current version. Results for a given `np.random.seed(x)` will not be identical to
  the old releases, but they are reproducible from now on.

### 2.10 Adaptive proposals are saved in their current state

A graceful exit (model failure, signal, periodic checkpoint) saves every proposal
in its **adapted** state: the state after the last complete iteration, matching
the saved samples. Resuming continues the adaptation from that state and never
starts it again.

State that must be kept, per proposal:

| Proposal | Adaptive state |
|---|---|
| `GaussianRandomWalk`, `CrankNicolson` | `scaling`, `t`, `k` (diminishing adaptation), `C` |
| `AdaptiveMetropolis` | as above, plus `AM_recursor` (running mean and covariance, its `t`) and the current `C` |
| `OperatorWeightedCrankNicolson` | as above, plus `state_operator`, `noise_operator` |
| `DREAMZ` | `Z` archive, `M`, `LCR`, `DeltaCR`, `pCR`, `mCR`, `scaling`, `t`, `k` |
| `DREAM` | as `DREAMZ`, plus the shared archive contents (`ArchiveManager`) and the proposal `id` |
| `MALA` | `scaling`, `t`, `k`. `posterior` is a reference to re-attach, not state |
| `KernelMALA` | as `MALA`, plus `Z` archive and the fitted `kernel` |
| `MultipleTry` | the state of the kernel proposal, recursively. The `RemotePosterior` actors are recreated |
| `MLDA` (coarsest level) | the coarsest proposal, plus every level's `bias` and `model_diff` |
| `PoissonPointProposal` | no adaptation, but it holds `prior` and the `moves` bound methods, which must pickle |

Design:

* The proposal is an attribute of its chain object (`Chain.proposal`,
  `DAChain.proposal`, the coarsest `MLDA.proposal`). It goes into the checkpoint
  with the chain, in the same `pickle.dump`. There is no separate copy that could
  get out of sync.
* **Matching the samples**: on a failure or an `"immediate"` signal, the rollback
  (2.2) puts the proposal back to its start-of-iteration snapshot. This matters
  when the interrupted iteration hit an adaptation step (`t % period == 0`, AM
  covariance update, KernelMALA refit). Without it, the saved proposal would be
  one adaptation ahead of the saved samples. With `"finish_iteration"` and periodic
  checkpoints, the proposal is saved at the iteration boundary, so no rollback is
  needed.
* **Resume never calls `setup_proposal`**:
  * the chain objects are loaded, not rebuilt, so their constructors (which call
    `setup_proposal`) do not run again
  * `MultipleTry._reconnect` only recreates the actors
  * `DREAM` re-links the archive without drawing a new initial `Z`
  * chains that never started (`pending`) are the only ones built fresh, from their
    saved, not-yet-set-up proposal copies
* References to drop and re-attach (`Proposal.__getstate__`/`__setstate__`):
  * `MALA.posterior`, `KernelMALA.posterior` and `PoissonPointProposal.prior`
    are re-attached from the chain's posterior on resume. This matters when the
    user supplies new posteriors.
  * `MALA.compute_gradient` is a bound method chosen from the model. Choose it again
    when re-attaching, in case the new posterior's model has a `gradient`.
* Failed evaluations in reject mode count as rejections in the acceptance rate the
  adaptive scaling uses (`accepted` list). That is consistent with the target
  pi(theta) x P(success | theta). Note it in the docs: a high failure rate shrinks
  the step size.
* For inspection: `load_checkpoint(path)["proposals"]` gives a readable summary per
  chain (`proposal.get_adaptive_state()`, a dict of the fields in the table). This
  also makes it possible to warm-start a new run with an adapted proposal:
  `tinyDA.proposal_from_checkpoint(path, chain=i)`.

---

## 3. Files touched

| File | Change |
|---|---|
| `tinyDA/exceptions.py` | **new**: `ModelEvaluationError`, `SamplingInterrupted`, internal `_Interrupted` |
| `tinyDA/rng.py` | **new**: seed spawning, `_chain_rng` context manager |
| `tinyDA/interrupt.py` | **new**: `_GracefulInterrupt` signal-handling context manager, periodic checkpoint timer |
| `tinyDA/checkpoint.py` | **new**: save, load, `resume`, `checkpoint_to_result`, pickling helpers |
| `tinyDA/posterior.py` | wrap model and likelihood calls; `None` output and NaN count as failures; `FailedLink` in reject mode |
| `tinyDA/link.py` | `failed` attribute, `FailedLink` subclass |
| `tinyDA/chain.py` | `_snapshot` / `_rollback`, try/except in `sample`, `alpha = 0` for failed links, `failed_evaluations`, failure attributes, `__getstate__` |
| `tinyDA/proposal.py` | `get_adaptive_state()` and `__getstate__`/`__setstate__` per proposal; `MLDA._snapshot/_rollback` (recursive); failed-link check in `make_mlda_proposal` / `make_base_proposal`; `Proposal._get_state/_set_state`; DREAMZ/KernelMALA archive truncation; `SharedArchiveProposal.__getstate__` |
| `tinyDA/ray.py` | Remote* catch and return state; threaded actors with `request_stop()` / `get_chain()`; parallel failure collection; `MultipleTry.__getstate__` / `_reconnect`; `ArchiveManager.set_archive` |
| `tinyDA/sampler.py` | new kwargs (`seed`, `on_model_failure`, `max_consecutive_failures`, `checkpoint_path`, `checkpoint_interval`, `handle_signals`, `interrupt_signals`); per-chain failure handling in the six helpers; partial results |
| `tinyDA/__init__.py` | exports |
| `docs/…`, `README.md` | documentation |
| `tests/test_checkpoint.py` | **new**: see below |

---

## 4. Tests (`tests/test_model_failures.py` for A and G, `tests/test_checkpoint.py` for the rest; fixtures in `tests/failing_models.py`)

### Test fixtures (defined at module level so they can be pickled)

* `FailingModel(base, fail_on_calls={k})`: counts calls and raises `RuntimeError`
  on the listed call numbers. `fail_on_calls` can be cleared after loading to
  simulate a transient failure. A failing call must not use the RNG.
* `NaNModel`: returns output that produces a NaN likelihood on call *k*.
* `NoneModel`: returns `None` on call *k*, like an external code whose output files
  cannot be read.
* Groups B to F run with `on_model_failure="checkpoint"`, because the default
  `"reject"` would not stop the chain.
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
3. A NaN likelihood counts as a failure. A `-inf` likelihood is a normal link.
4. A `None` output counts as a failure. Any other output that is not an array
   still raises `TypeError`.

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
    {GaussianRandomWalk(adaptive), CrankNicolson(adaptive), AdaptiveMetropolis,
    OperatorWeightedCrankNicolson(adaptive), MALA(adaptive), KernelMALA,
    DREAMZ(adaptive), PoissonPointProposal (MH only)}:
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
21. `on_model_failure="raise"` raises `SamplingInterrupted` with `checkpoint_path`
    and a partial result. `on_model_failure="checkpoint"` warns and returns
    `status == "incomplete"`.
22. No failure: no checkpoint file is written, and the result dict has exactly the
    same keys as before (regression guard). All existing tests still pass.
23. `checkpoint_interval`: with a slow fake model (`time.sleep`) and a short
    interval, the file appears during the run. Resuming from it (as if the process
    had been killed) gives a correct, complete run.

### F. Parallel mode (`pytest.importorskip("ray")`)

24. MH / DA / MLDA with `n_chains=2`, one chain failing: the other chain finishes,
    the checkpoint holds both, and resume (parallel and `force_sequential`)
    finishes. With a fixed `seed`, the result is identical to an uninterrupted
    parallel run, and to an uninterrupted sequential run.
25. A failure in an actor constructor is treated as a chain that has not started.
26. `MultipleTry` coarse proposal: a failure inside a `RemotePosterior` is caught.
    After resume, the `RemotePosterior`s are recreated and the kernel adaptation
    state is kept (`kernel.t`, `kernel.scaling` unchanged).
27. `DREAM` with a shared archive: the archive contents are saved and restored to a
    new `ArchiveManager`, and every chain's proposal is linked to it again.

### G. Rejecting failed evaluations (`on_model_failure="reject"`, the default)

28. MH / DA (fine and coarse failure) / MLDA (every level): a failure is never
    accepted, and the run finishes with the full number of iterations. The list
    consistency checks still pass.
29. `failed_evaluations` records the iteration, level, parameters and error, and the
    result dict contains it.
30. With `fail_if(theta[0] > 1)`, no samples have `theta[0] > 1`, and the samples
    in the remaining region are not affected: compare the mean with a run on a prior
    truncated to that region.
31. A failure that is independent of theta (fails every 5th call) gives the same
    posterior mean and variance within the tolerances in `test_sampler.py`.
32. Failures are handled with the adaptive error model (state-independent and
    state-dependent), MALA (no gradient call on a failed link) and `MultipleTry`.
33. With the default `max_consecutive_failures=3`:
    * 2 failures in a row followed by a success (even a rejected one) keep the chain
      running
    * 3 failures in a row stop the chain and save a checkpoint
    * ordinary rejections never count
    * failures on the coarse and fine levels add to the same counter
    * resume works and starts with the counter at 0
    * `None` disables the switch
34. Initial point: a failed draw from the prior is redrawn, and a failed initial
    point given by the user raises `ModelEvaluationError` with a clear message.
35. The random-number stream does not depend on failures: a run with
    reject-failures keeps the same RNG state at each iteration as a run where the
    same proposals are rejected normally.

### H. Interruptions

36. Send `SIGINT`, then `SIGTERM`, to the process from a timer thread
    (`signal.pthread_kill` / `os.kill` on itself) while a slow fake model is running:
    * `sample()` returns `status == "interrupted"`
    * the checkpoint exists and the list consistency checks pass
    * resume reproduces the uninterrupted reference exactly
37. A model run killed by the interrupt (the fake model raises after the signal) is
    **not** recorded in `failed_evaluations` and is not rejected.
38. `SIGUSR1` (default `"finish_iteration"`):
    * the current iteration completes before the run stops (the iteration count is
      one higher than with `SIGTERM` at the same moment)
    * the model run in progress is kept
    * in sequential mode, chains that had not started are left in `pending`
    * `SIGTERM` after `SIGUSR1` during the same iteration still rolls back
      immediately
    * a custom `interrupt_signals` overrides the default
    * skip the test where `signal.SIGUSR1` is missing
39. A second signal escapes as `KeyboardInterrupt`.
40. The signal handlers are restored after `sample()` returns, whether it finished
    normally, failed or was interrupted.
41. `handle_signals=False` leaves the handlers alone, and called from a thread that
    is not the main thread, nothing is installed and nothing crashes.
42. Ray (skip unless available): `request_stop()` while sampling in parallel returns
    consistent states from every actor, which can be resumed.

### I. Seeding

43. The same `seed` gives identical results twice. Different seeds give different
    results.
44. With a fixed `seed`, sequential and parallel runs give identical chains (MH / DA
    / MLDA, `n_chains=3`).
45. Chain *i* does not depend on `n_chains`: chain 0 is the same with `n_chains=1`
    and with `n_chains=3`.
46. With `seed=None`, calling `np.random.seed(x)` before `sample()` makes the run
    reproducible, and `result["seed"]` reproduces it when passed as `seed`.
47. The global `np.random` state after `sample()` does not depend on how many
    iterations the chains ran. Only the root-entropy draw uses it.
48. The checkpoint stores each chain's `_rng_state` and `seed_entropy`. Test 15
    passes in both modes.

### J. Adaptive proposal state

49. For every adaptive proposal in the table in 2.10, with the failure (or the
    `SIGTERM`) at an iteration **where an adaptation step happens**
    (`t % period == 0`; AM covariance update; KernelMALA refit after `t0`):
    * the saved proposal state equals the state after the last complete iteration,
      compared field by field (`scaling`, `t`, `k`, `C`, `AM_recursor` moments, `Z`,
      `LCR`, `DeltaCR`, `pCR`, operators, kernel)
    * it is not the start-up state and not the half-adapted state
50. The same at an iteration with no adaptation step, and with `SIGUSR1`. There the
    saved state equals the state after the finished iteration.
51. Resume does not call `setup_proposal` (spy with `monkeypatch`), and the adaptation
    continues: `t` keeps counting from the saved value, and `k` is not reset.
52. `MultipleTry(adaptive kernel)`: the kernel state is kept and the
    `RemotePosterior`s are recreated (ray).
53. `DREAM`: the shared archive after resume equals the archive at the exit, with no
    new initial draw (ray).
54. `MALA` resumed with new `posteriors=`: the gradient and posterior references
    point to the new posterior.
55. `get_adaptive_state()` returns the expected keys per proposal.
    `proposal_from_checkpoint` gives a proposal that can start a fresh chain with
    the adapted `scaling`/`C`.

---

## 5. Order of implementation (suggested commits)

1. **Done.** `exceptions.py`, `FailedLink`, `Posterior` wrapping (`None` output,
   NaN), `get_MAP`/`get_ML` treat a failed evaluation as +inf, with tests A
   (`tests/test_model_failures.py`, fixtures in `tests/failing_models.py`).
   Until step 2 lands, a NaN likelihood during sampling raises instead of being
   rejected silently.
2. **Done.** Reject mode in all chain loops, `failed_evaluations`,
   `max_consecutive_failures`, initial-point redraw, with tests G. This alone
   already makes the astrophysics runs survive crashed model runs. Notes:
   * The handling lives in `tinyDA/failures.py` (`FailureTracker`, one per chain,
     shared by all MLDA levels). Chains, `sample()` and the parallel chains take
     `on_model_failure` (`"reject"`/`"raise"`), `max_consecutive_failures` and
     `max_initial_draws`.
   * Until checkpointing exists (steps 5 and 6), hitting
     `max_consecutive_failures` raises `ConsecutiveFailuresError` (a
     `ModelEvaluationError`). The DA/MLDA lists can be left mid-iteration then;
     step 4's rollback fixes that.
   * Failures in the adaptive error model's `update_link` of the *current* state
     cannot be rejected, because no proposal is involved, so they are raised.
   * `MultipleTry`: a failed candidate gets weight -inf inside `RemotePosterior`.
     Only the chain's own evaluation of the chosen candidate counts as a
     failure, so candidate failures are not in `failed_evaluations`.
   * Result dicts get one extra key, `"failed_evaluations"`
     (`{chain index: [records]}`), so test 22 must allow it.
   * `sample()` no longer draws the initial points itself. Each chain draws
     its own, so that it can draw again.
   * `tests/conftest.py` puts `tests/` on `PYTHONPATH` so that Ray workers can
     import the test models.
3. **Done.** Seeding per chain (`rng.py`, `seed`), with tests I
   (`tests/test_seeding.py`). This comes first so that the rollback and the
   checkpoints can be built on each chain's own random state. Notes:
   * Chains take `rng_state=` and use it in `__init__` and `sample()` (decorators
     in `rng.py`). Without it, they use the global generator as before. Ray
     actors get it the same way, so sequential and parallel runs are identical.
   * `sample()` returns `"seed"` (the root entropy).
   * Fixed: scipy distributions that are pickled (sent to Ray actors) or
     deep-copied (`sample()` copies the proposal per chain) drew from a frozen
     copy of the global generator. Parallel chains got the same draws from the
     prior, and in parallel mode since step 2 they would all have started at the
     same point. Copies of an `IndependenceSampler` drew the same proposals.
     `Posterior` and `Proposal` now point such distributions back to the global
     generator (`GlobalRNGState` mixin). A distribution with its own
     `random_state` is left alone.
   * Also seeded from the stream now: DREAMZ's Latin hypercube archive (it used
     fresh OS entropy) and `PoissonPointProposal.shuffle` (it used Python's
     `random`).
4. **Done.** Rollback of unfinished iterations for `Chain`, `DAChain`,
   `MLDA`/`MLDAChain`, and `get_adaptive_state()`, with tests B and J
   (`tests/test_rollback.py`). Notes:
   * The loop body of each chain is now `_iterate()`. `sample()` runs each
     iteration through `_run_iteration()`, which takes a `Snapshot`
     (`tinyDA/snapshot.py`) first and restores it if the iteration raises
     anything (`BaseException`, so `KeyboardInterrupt` too). The error is kept in
     `chain.failure`; `chain.failed` tells if the last `sample()` call stopped.
   * The snapshot is cheap: shallow copies of the `__dict__` of the chain and of
     the stateful objects below it (classes with `_snapshot_recurse = True`, and
     likelihoods with `set_bias()`), plus each list's length and last element,
     plus the global generator's state. Arrays changed in place are listed in
     `_snapshot_copy` (only DREAMZ's `LCR` and `DeltaCR`). The pickling hooks
     move to step 5, where they are needed.
   * Proposals list their adaptive state in `_adaptive_attributes`;
     `get_adaptive_state()` returns a deep copy (AM adds its recursor, MLDA
     nests the next-coarser level and its bias, `MultipleTry` its kernel).
   * Rolling back removes the failure records of the unfinished iteration from
     the chain. `ConsecutiveFailuresError.failed_evaluations` keeps the records
     of the streak, so they are not lost.
   * Fixed: `KernelMALA` without adaptation crashed because `period` was only
     set when adaptive.
5. **Done.** `checkpoint.py`: `save_checkpoint`, `load_checkpoint`,
   `checkpoint_to_result`, with tests C (`tests/test_checkpoint.py`). Notes:
   * No `__getstate__` hooks on the chains or proposals. That would also change
     what Ray sends to the actors (e.g. DREAM needs its archive handle there).
     Instead, the checkpoint pickler stores references (`persistent_id`):
     * posteriors are pickled on their own, all together if possible, else one
       by one. One that cannot be pickled is left out with a warning, and
       loads as a `MissingPosterior` placeholder. `load_checkpoint(path,
       posteriors=[...])` puts given posteriors in its place, and everywhere
       else a chain refers to them (e.g. `MALA.posterior`).
     * Ray handles (`MultipleTry.posteriors`, DREAM's `archive_reference`) are
       saved as None. Step 8 reconnects them.
     * exceptions that cannot be pickled and loaded again become a
       `SavedError` with their message and traceback.
   * The body (chains, pending chains, settings) is pickled in one pass, so
     links shared between lists, levels and chains stay shared.
   * cloudpickle is used if available (or Ray's copy), so lambdas and local
     classes can be saved.
   * Settings are read from the chains (sampler, levels, subchain lengths,
     store_coarse_chain, ...); `sample()` adds the rest in step 6.
   * `checkpoint_to_result(trim=True)` cuts each level to its shortest chain so
     that `to_inference_data` works; not-started chains are left out
     (`chain_indices`), and `status` says whether the run is complete.
   * The shared test helpers moved to `tests/chain_helpers.py`.
   * Found, not fixed (not part of this branch): adaptive `CrankNicolson` can
     scale beyond 1, which gives NaN proposals (seen with MLDA).
6. **Done.** `resume()` for sequential MH/DA/MLDA, saving from `sample()`, and
   `checkpoint_interval`, with tests D and E (`tests/test_resume.py`). Notes:
   * `sample()` takes `on_model_failure` = "reject" / "checkpoint" / "raise",
     `checkpoint_path` (default "tinyDA_checkpoint.pkl", None saves nothing)
     and `checkpoint_interval`. The chains themselves only reject or raise;
     a raised failure stops the run, which saves and then warns and returns
     the samples so far ("checkpoint", and "reject" after
     `max_consecutive_failures`), or raises `SamplingInterrupted` ("raise",
     with the model error as `__cause__`).
   * The three sequential helpers are replaced by `_SequentialRun`, which
     builds each chain when it is its turn, so chains that were not started
     are saved as pending entries (initial parameters, proposal, stream) and
     built on resume. A chain whose initial point fails stays pending.
   * Periodic checkpoints use a new `callback` of the chains' `sample()`,
     called after each complete iteration, with the chain's stream brought up
     to date (`sync_chain_rng`). With an interval, a final, complete
     checkpoint is written at the end. Parallel mode warns and ignores it
     until step 8.
   * The checkpoint also saves the run's posteriors (so a run that stopped
     before any chain started can be resumed) and the last `set_bias`
     arguments of each likelihood: recomputing the bias from the bias objects
     would not be exact for MLDA, where the coarsest level uses the finer
     biases of an earlier step. Given posteriors get the saved bias.
   * `resume()` options: `posteriors`, `iterations` (a new target),
     `restore_rng`/`seed`, `on_model_failure`, `max_consecutive_failures`,
     `checkpoint_path` (default: the file being resumed) and
     `checkpoint_interval`. The count of failures in a row starts from 0.
     It raises a clear error for missing posteriors, and for MultipleTry and
     DREAM (reconnecting comes in step 8). Parallel resume comes in step 8.
   * Tests run in a temporary working directory (`conftest.py`), with the
     repository root on `PYTHONPATH` for the Ray workers.
7. **Done.** Signal handling (`tinyDA/interrupt.py`), with tests H
   (`tests/test_interrupt.py`), for sequential sampling. Notes:
   * `sample()` and `resume()` take `handle_signals=True` and
     `interrupt_signals` (default `{"SIGINT": "immediate", "SIGTERM":
     "immediate", "SIGUSR1": "finish_iteration"}`). The handlers are installed
     by `_SequentialRun.run()` (`GracefulInterrupt`), only in the main thread,
     and restored afterwards.
   * "immediate" raises `Interrupted` (a `BaseException`, so it passes model
     wrappers that catch `Exception`) from the handler; the iteration is rolled
     back. "finish_iteration" sets a flag, checked by the chains' per-iteration
     callback and before each chain starts, so chains not started stay pending.
   * The run saves and returns the samples so far with `"status":
     "interrupted"` and `"signal"` (the signal that stopped it), with a warning.
   * A model failure after a signal (also one caught by the wrapper, which
     returns None) raises `Interrupted` in the failure tracker: rolled back,
     not rejected or recorded.
   * A second "immediate" signal restores the previous handlers and raises
     `KeyboardInterrupt`, also while the checkpoint is written (the temporary
     file is removed).
   * Parallel mode was added in step 8.
8. **Done.** Ray: failure capture inside actors, stopping, reconnecting
   `MultipleTry` / `DREAM`, with tests F and test 42 (`tests/test_parallel.py`).
   Notes:
   * `sample()` and `resume()` use one driver for both modes: `_make_run()`
     picks `_SequentialRun` or `_ParallelRun`. Parallel is used with Ray, more
     than one chain still to run, no `MultipleTry` (it uses Ray itself) and
     without `force_sequential`. The old `_sample_parallel*` helpers are gone;
     the legacy `ParallelChain` classes are unchanged but no longer used by
     `sample()`.
   * Each chain runs in a threaded `_ChainActor` (`tinyDA/ray.py`) that builds
     or continues the chain, returns `complete` / `interrupted` / `failed` with
     the chain (pickled, so arrays are writable in the driver), and keeps a
     pickled copy after each `checkpoint_interval`. `request_stop()` stops after
     the iteration, or at once by raising `AsyncInterrupted` in the sampling
     thread (rolled back like a signal).
   * The driver polls `ray.wait()` every 0.05 s. Immediate signals only set a
     flag there (`raise_immediately=False`), because raising inside `ray.wait()`
     gives a `SystemError`. On a signal it asks all actors to stop and waits up
     to `PARALLEL_STOP_TIMEOUT` (10 s); a chain that does not stop in time is
     saved from its latest periodic copy, with a warning.
   * A failed chain (checkpoint/raise mode, or reject mode at the limit) lets
     the other chains finish, then the run saves and stops. An actor that dies
     (not a model failure) is saved from its latest copy, or from before; the
     others finish, the state is saved and the error is raised.
   * `ray.init()` is only called when Ray is not initialised yet: it reinstalls
     its own SIGTERM handler each time.
   * Actors deepcopy the chain and pending entry, since Ray passes numpy arrays
     read-only.
   * Shared likelihood state: sequential runs share the posteriors, so the
     adaptive error model bias of one chain leaked into the next (also before
     this branch). New chains now start from the likelihoods as they were
     before any chain (`fresh_likelihoods`), and continuing chains get their
     own full likelihood state back (`chain_biases`, the likelihood attributes,
     since `set_bias()` does not always compute the inverse covariance again).
     Sequential and parallel runs now give the same result.
   * `MultipleTry.reconnect()` creates the remote posteriors again on resume,
     keeping the kernel's adaptation. DREAM's shared archive is saved
     (`ArchiveManager.get_state()`) and a new manager is created from it on
     resume. Archive entries of an iteration that was rolled back are not
     removed.
9. **Done.** Docs: `docs/modules/checkpoint.rst` (failure options, the
   statistical caveat, a model wrapper with a timeout, checkpoints, resuming,
   signals, a SLURM job script with `--signal`, and the API), linked from the
   index and the sampler page; a README section; and the executed example
   notebook `examples/Failed Model Evaluations and Resuming.ipynb`. Notes:
   * The notebook showed that failures tied to a region next to the
     posterior can trip `max_consecutive_failures=3`; the docs say to raise
     the limit (or use `None`) then.
   * The progress-bar lines are stripped from the notebook's stored outputs
     (they were 2 MB).
   * `numpydoc_show_inherited_class_members` is off for the exceptions and
     `DREAM` (inherited methods without stubs gave warnings).
10. **Done.** Follow-ups from the plan: `tinyDA.proposal_from_checkpoint(checkpoint,
    chain=0)` (tests in `tests/test_warm_start.py`), and the docs note that failed
    proposals count as rejections for the adaptive scaling, so a high failure
    rate shrinks the step size. Notes:
    * The proposal is a copy of the chain's coarsest proposal, without its links
      to the old run (DREAM archive manager, MultipleTry remote posteriors).
    * `setup_proposal()` resets history-based state (the sample moments of
      `AdaptiveMetropolis`, the archive of `DREAMZ`/`DREAM`, the archive and
      kernel of `KernelMALA`), so the chains now call `_setup_for_chain()`,
      which puts the adaptive state back for a proposal marked by
      `_prepare_warm_start()`. `DREAMZ.setup_proposal()` takes the saved archive
      instead of drawing one, so `DREAM` shares that archive and no random
      numbers are drawn for it. Proposals that are not marked behave as before.
    * The counters (`t`, `k`) are kept, so adaptation continues where it was
      (diminishing adaptation is not restarted).
11. **Done.** `AdaptiveMetropolis` estimates its sample moments only from the
    samples from iteration `t0` on (before, `t0` only delayed when the estimate was
    first used, and it included the whole chain from the start). A chain that starts
    far from the posterior otherwise carries its burn-in trajectory in the
    covariance, which then is far too wide and decays only as 1/t: in a 6-d test
    started 3 units away, acceptance was 0.02-0.15 over 40000 iterations; with the
    estimate starting after the burn-in it is 0.20-0.26. The covariance is replaced
    every `period` iterations after `t0`. `t0 = 0` (the default) is unchanged.
    Tests in `tests/test_adaptive_metropolis.py`. The DA example now starts at the
    prior covariance and passes `adaptive=am_adaptive`, which it had defined but
    not used.

---

## 6. Decisions

Settled from the use case (astrophysics models that sometimes crash or time out,
with no readable output, on a cluster with wall-time limits):

* **Failed evaluations are rejected by default** (`on_model_failure="reject"`).
  `max_consecutive_failures=3` is the switch to "stop and save"; only failed
  evaluations count towards it, not ordinary rejections.
* **`None` output and NaN count as failures.** They are also rejected by default,
  so there is no change for current users, other than that the failures are now
  recorded.
* **Timeouts are enforced in the model wrapper**, not inside tinyDA. The docs give
  an example.
* **`SIGINT` and `SIGTERM` roll back, save and exit at once. `SIGUSR1` is caught
  by default as the early warning: finish the iteration, save, exit.** All of
  this can be configured with `interrupt_signals`.
* **Adaptive proposals are saved in their current state** and continue from it
  when resumed. They are never reset (2.10).
* **Periodic checkpointing (`checkpoint_interval`) is part of this branch, but off
  by default.** It is the only protection against `SIGKILL` and node failure.
* **Parallel mode**: the healthy chains finish when one fails. On an interruption,
  every actor is asked to stop.
* **Seeding per chain**: a `seed` argument with `SeedSequence.spawn` (2.9).

No open decisions remain. Implementation can start with step 1.
