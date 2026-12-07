Failures, Checkpoints and Resuming
==================================

.. toctree::
   :maxdepth: 2
   :caption: Contents:

.. autosummary::
    :nosignatures:

    tinyDA.resume
    tinyDA.save_checkpoint
    tinyDA.load_checkpoint
    tinyDA.checkpoint_to_result
    tinyDA.proposal_from_checkpoint
    tinyDA.ModelEvaluationError
    tinyDA.ConsecutiveFailuresError
    tinyDA.SamplingInterrupted

Expensive forward models, e.g. external simulation codes, sometimes fail:
they crash, run into a time limit, or their output cannot be read. Long runs
on a cluster are also stopped at the end of the job's wall time.
:func:`tinyDA.sample` deals with both, for all samplers (Metropolis-Hastings,
Delayed Acceptance, MLDA), all proposals, with or without the adaptive error
model, and sequentially or in parallel. The example notebook *Failed Model
Evaluations and Resuming* in the `examples`_ shows all of this in action.

.. _`examples`: https://github.com/mikkelbue/tinyDA/tree/main/examples

Failed model evaluations
------------------------

A model evaluation fails if the forward model raises an exception or returns
``None`` (e.g. because the output files of an external code could not be
read), or if the likelihood raises an exception or is NaN.
``on_model_failure`` sets what happens then:

* ``"reject"`` (default): the proposal is treated as extremely unlikely
  (posterior :math:`-\infty`) and rejected. The failure is recorded in
  ``result["failed_evaluations"]``, a list per chain with the iteration, the
  level, the parameters, the reason, the error and the runtime of each
  failed evaluation. If ``max_consecutive_failures`` evaluations (default 3,
  on any level) fail in a row, the model or the computing environment is
  probably broken, and sampling stops as with ``"checkpoint"``. Ordinary
  rejections do not count, and any successful evaluation resets the count.
  If the model fails in a region of the parameter space close to the
  posterior, the chain can propose there several times in a row: raise the
  limit, or turn it off with ``None``.
* ``"checkpoint"``: the first failure stops sampling. The state of all chains
  is saved to ``checkpoint_path``, a warning is issued, and the samples so far
  are returned with ``"status": "incomplete"``.
* ``"raise"``: as ``"checkpoint"``, but :class:`tinyDA.SamplingInterrupted` is
  raised after saving. It holds the path and the samples so far, and has the
  :class:`tinyDA.ModelEvaluationError` as its cause.

A failed initial point drawn from the prior is drawn again (up to
``max_initial_draws`` times). A failed initial point given by the user raises
:class:`tinyDA.ModelEvaluationError`.

What is sampled when failures are rejected
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rejecting failed evaluations samples
:math:`\pi(\theta \mid d)\,P(\text{model succeeds} \mid \theta)`, normalised.
What this means depends on how the failures depend on the parameters:

* **Failures tied to a region** (non-physical or numerically unstable
  parameters): the posterior is restricted to the region where the model
  works. This is usually what is wanted.
* **Failures that do not depend on the parameters** (e.g. a flaky file
  system): the target is unchanged. The chain only gets stickier.
* **A failure probability that depends on the parameters** (e.g. runtimes
  close to a time limit in part of the parameter space): the posterior is
  biased away from where failures are likely. Check
  ``result["failed_evaluations"]`` for this.

Failed evaluations also affect **adaptive proposals**: a failed proposal
counts as a rejection in the acceptance rate that sets the adaptive scaling.
This is consistent with the target above, but a high failure rate shrinks
the step size, since the scaling is lowered until the acceptance rate
(failures included) reaches its target. If many proposals fail, e.g. because
the posterior lies against a region where the model fails, expect smaller
steps and a slower-mixing chain.

A wrapper for external models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A wrapper around an external code should turn every way the code can fail
into an exception or ``None``, and stop runs that hang:

.. code-block:: python

    import os
    import subprocess
    import numpy as np

    class ExternalModel:
        def __init__(self, timeout):
            self.timeout = timeout

        def __call__(self, parameters):
            output = "output.txt"
            if os.path.exists(output):
                os.remove(output)  # never read an old output
            try:
                subprocess.run(
                    ["./my_simulation", *map(str, parameters), output],
                    timeout=self.timeout,
                    check=True,  # a non-zero exit status raises
                )
            except subprocess.TimeoutExpired:
                return None  # killed: a failed evaluation
            try:
                return np.loadtxt(output)
            except OSError:
                return None  # the output could not be read

Catch only ``Exception`` (or more specific errors), never ``BaseException``:
tinyDA stops at a signal with its own ``BaseException``, which must pass
through the wrapper. Choose the time limit with the caveat above in mind.

Checkpoints
-----------

A checkpoint holds everything needed to continue exactly where sampling
stopped: the chains on all levels, the proposals in their adapted state
(also DREAM's shared archive), the adaptive error models, the random-number
stream of each chain, the failure records, the settings of the run, and the
error that stopped it (with its traceback). A chain that fails is first
rolled back to its last complete iteration, so a checkpoint never holds an
unfinished iteration. The file is written atomically, so a checkpoint is
never half-written.

A checkpoint is written to ``checkpoint_path`` (default
``"tinyDA_checkpoint.pkl"``, ``None`` for no checkpoint) when sampling stops
early, and every ``checkpoint_interval`` seconds if that is given (default
``None``, off). Periodic checkpoints are the only protection against the
process being killed without warning (``SIGKILL``, a node failure), and they
are strongly recommended for parallel runs on a cluster. Choose an interval
that is long compared to an iteration. ``store_coarse_chain=False`` makes the
checkpoints of Delayed Acceptance and MLDA runs much smaller.

Use :func:`tinyDA.load_checkpoint` to inspect a checkpoint, and
:func:`tinyDA.checkpoint_to_result` to get the samples in it in the format
of :func:`tinyDA.sample` (e.g. for :func:`tinyDA.to_inference_data`).

Models that cannot be pickled are left out of the checkpoint, with a warning;
pass the posteriors to :func:`tinyDA.resume` then. Checkpoints are pickle
files: only load checkpoints that you trust.

Resuming
--------

:func:`tinyDA.resume` continues from a checkpoint:

.. code-block:: python

    result = tda.resume("tinyDA_checkpoint.pkl")

    # with fixed posteriors (e.g. a repaired model), more iterations.
    result = tda.resume("tinyDA_checkpoint.pkl",
                        posteriors=my_posteriors, iterations=20000)

The chains continue with the same samples, proposals, error models and
random-number streams, so the result is the same as that of a run that never
stopped (with the same ``seed``), provided the failure does not happen again.
The failed proposal is proposed again; pass ``restore_rng=False`` to continue
with new random numbers, e.g. if the model always fails there. A run can be
resumed in parallel when it was sequential, and the other way round, with the
same result. Resuming a checkpoint of a complete run returns its result
without sampling.

In parallel mode, a chain that fails does not stop the others: they finish
first, then the state of all chains is saved. ``MultipleTry`` proposals are
connected to new Ray actors on resume, keeping their adaptation.

Starting a new run with an adapted proposal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`tinyDA.proposal_from_checkpoint` returns the adapted proposal of a
chain in a checkpoint (for Delayed Acceptance and MLDA, that of the coarsest
level), to start a *new* run with it, e.g. with more chains or with other
posteriors:

.. code-block:: python

    proposal = tda.proposal_from_checkpoint("tinyDA_checkpoint.pkl", chain=0)
    result = tda.sample(my_posteriors, proposal, iterations=20000, n_chains=8)

The proposal keeps its adaptive state (the scaling, the covariance, the
adaptation counters, the sample moments of ``AdaptiveMetropolis``, the
archive of ``DREAMZ``, ``DREAM`` and ``KernelMALA``, the kernel of
``MultipleTry``) when the new chains are set up, and continues to adapt from
there. Unlike :func:`tinyDA.resume`, the new run does not continue the
samples of the old one.

Graceful exit on signals
------------------------

While :func:`tinyDA.sample` or :func:`tinyDA.resume` samples, they catch
these signals by default (``interrupt_signals`` changes them, and
``handle_signals=False`` turns this off):

============  ===================================  ======================================
Signal        Sent by                              What tinyDA does
============  ===================================  ======================================
``SIGINT``    Ctrl-C, Jupyter's interrupt button   stop at once (``"immediate"``)
``SIGTERM``   the job scheduler at the wall time   stop at once (``"immediate"``)
``SIGUSR1``   an early warning (see below)         finish the iteration, then stop
                                                   (``"finish_iteration"``)
============  ===================================  ======================================

``"immediate"`` rolls the iteration in progress back to the last complete one
(a model run in progress is lost), which fits the short grace period between
``SIGTERM`` and ``SIGKILL`` (often 30 seconds). ``"finish_iteration"`` loses
no model run; an ``"immediate"`` signal that comes later still stops at once.
Either way, the state is saved to ``checkpoint_path``, and the samples so far
are returned with ``"status": "interrupted"`` and ``"signal"``. A second
``"immediate"`` signal stops the process at once. A model evaluation that
fails after a signal (the external model processes usually receive it too) is
part of the interruption: it is rolled back, not rejected or recorded.

Signals are caught only in the main thread, and the previous handlers are
restored afterwards. Note that ``SIGUSR1`` no longer stops the process while
tinyDA samples. In parallel mode, every chain is asked to stop; a chain that
does not stop within 10 seconds is saved as it was before (from the latest
periodic checkpoint, if any).

Long runs with SLURM
~~~~~~~~~~~~~~~~~~~~

Ask SLURM for an early warning, and resume when the job is submitted again:

.. code-block:: bash

    #!/bin/bash
    #SBATCH --time=24:00:00
    # SIGUSR1 to the batch shell 15 minutes before the end.
    #SBATCH --signal=B:USR1@900

    # 'exec': Python becomes the batch shell's process, and gets SIGUSR1.
    exec python run_sampler.py

.. code-block:: python

    # run_sampler.py
    import os
    import tinyDA as tda

    CHECKPOINT = "run.pkl"

    if os.path.exists(CHECKPOINT):
        # continue where the last job stopped (a finished run is
        # returned without sampling).
        result = tda.resume(CHECKPOINT, posteriors=my_posteriors)
    else:
        result = tda.sample(
            my_posteriors, my_proposal, iterations=20000, n_chains=4,
            seed=1234, checkpoint_path=CHECKPOINT,
            checkpoint_interval=1800,  # also save every 30 minutes
        )

* The lead time must be longer than one iteration (for Delayed Acceptance, a
  coarse subchain plus one fine model run) plus the time to write the
  checkpoint. If the iteration does not finish in time, the scheduler's
  ``SIGTERM`` still stops it at once.
* With ``B:``, only the batch shell receives ``SIGUSR1``, so external model
  processes are not disturbed. When Python is started with ``srun``, use
  ``--signal=USR1@900`` (without ``B:``) instead.

Resume function
---------------

.. autofunction:: tinyDA.resume

Saving and loading checkpoints
------------------------------

.. autofunction:: tinyDA.save_checkpoint

.. autofunction:: tinyDA.load_checkpoint

.. autofunction:: tinyDA.checkpoint_to_result

.. autofunction:: tinyDA.proposal_from_checkpoint

Exceptions
----------

.. autoclass:: tinyDA.ModelEvaluationError

.. autoclass:: tinyDA.ConsecutiveFailuresError

.. autoclass:: tinyDA.SamplingInterrupted
