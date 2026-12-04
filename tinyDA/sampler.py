# external imports
import copy
import os
import time
import warnings
from itertools import compress
import scipy.stats as stats

# internal imports
from .chain import *
from .proposal import *
from .distributions import *
from .exceptions import ModelEvaluationError, SamplingInterrupted
from .checkpoint import (
    save_checkpoint,
    load_checkpoint,
    checkpoint_to_result,
    get_posteriors,
    iterations_completed,
)
from .rng import spawn_chain_states
from .interrupt import (
    GracefulInterrupt,
    Interrupted,
    check_interrupt_signals,
    raise_if_interrupted,
)

# what tinyDA.sample() can do when a model evaluation fails.
ON_MODEL_FAILURE_OPTIONS = ("reject", "checkpoint", "raise")

# the default path of checkpoints.
DEFAULT_CHECKPOINT_PATH = "tinyDA_checkpoint.pkl"

# check if ray is available and set a flag.
try:
    from .ray import *

    ray_is_available = True
except ModuleNotFoundError:
    ray_is_available = False


def sample(
    posteriors,
    proposal,
    iterations,
    n_chains=1,
    initial_parameters=None,
    subchain_length=1,
    randomize_subchain_length=False,
    adaptive_error_model=None,
    store_coarse_chain=True,
    force_sequential=False,
    force_progress_bar=False,
    subsampling_rate=None,
    on_model_failure="reject",
    max_consecutive_failures=3,
    max_initial_draws=10,
    seed=None,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    checkpoint_interval=None,
    handle_signals=True,
    interrupt_signals=None,
):
    """Returns MCMC samples given a tinyDA.Posterior and a tinyDA.Proposal.
    This function takes as input a tinyDA.Posterior instance, or a list of
    tinyDA.Posterior instances. If a single instance is provided, standard
    single-level Metropolis-Hastings MCMC is completed. If a list with two
    tinyDA.Posterior instances is provided, Delayed Acceptance MCMC will be
    completed using the first list item as the coarse model and the second list
    item as the fine model. If a list with more than two instances of
    tda.Posterior is given, MLDA sampling is completed. In this case, the
    list of posteriors must be in increasing order, with the coarsest model
    first and the finest model last. The tinyDA.Posterior instances wrap both
    the prior, likelihood and the forward model(s), and must be initialised
    first. A tinyDA.Proposal and the required number of MCMC iterations must
    also be provided to tinyDA.sample(). The function then returns a dictionary
    containing chain information and MCMC samples in the form of tinyDA.Link
    instances. Use tinyDA.to_inference_data() to convert the output to an
    arviz.InferenceData object.

    Parameters
    ----------
    posteriors : list or tinyDA.Posterior
        A list of tinyDA.Posterior instances or a single instance. If
        posteriors is a single tinyDA.Posterior or a list with one
        tinyDA.Posterior instance, tinyDA.sample() will run standard
        single-level Metropolis-Hastings MCMC. If posteriors is a list
        containing two tinyDA.Posterior instances, tinyDA.sample() will
        run Delayed Acceptance MCMC with the first list item as the
        coarse model and the second list item as the fine model.
    proposal : tinyDA.Proposal
        The MCMC proposal to be used for sampling. If running (Multilevel)
        Delayed Acceptance sampling, the proposal will be used as the
        coarsest proposal.
    iterations : int
        Number of MCMC samples to generate on the finest level.
    n_chains : int, optional
        Number of independent MCMC samplers. Default is 1.
    initial_parameters : list or numpy.ndarray or None, optional
        The parameters of the initial sample. If a list is provided, each
        item will serve as the initial sample of the independent MCMC
        samplers. If a numpy.ndarray is provided, all MCMC sampler will
        have the same initial sample. If None, each MCMC sampler will be
        initialised with a random draw from the prior. Default is None.
    subchain_length : list or int, optional
        The subchain length(s). If subchain_length is a list, it must have
        length len(posteriors) - 1, in increasing order. If it is an int,
        the same subchain length will be used for all levels. If running
        single-level MCMC, this parameter is ignored. Default is 1,
        resulting in "classic" DA MCMC for a two-level model.
    randomize_subchain_length: bool, optional
        Randomizes the subchain length, as described in Lykkegaard et al. 
        (2023). Default is false.
    adaptive_error_model : str or None, optional
        The adaptive error model, see e.g. Cui et al. (2019). If running
        single-level MCMC, this parameter is ignored. Default is None
        (no error model), options are 'state-independent' or 'state-dependent'.
        If an error model is used, the likelihood MUST have a set_bias()
        method, use e.g. tinyDA.AdaptiveGaussianLogLike.
    store_coarse_chain : bool, optional
        Whether to store the coarse chain. Disable if the sampler is
        taking up too much memory. Default is True.
    force_sequential : bool, optional
        Whether to force sequential sampling, even if Ray is installed.
        Default is False.
    force_progress_bar : bool, optional
        Whether to force printing of progress bar for parallel sampling.
        This will result in "messy" progress bar output, unless Ray is
        patched.
    subsampling_rate : int, optional
        Deprecated, use subchain_length.
    on_model_failure : str, optional
        What to do when a model or likelihood evaluation fails, i.e. when
        the model raises an exception or returns None, or when the
        likelihood raises an exception or is NaN.
        'reject' (default) treats the proposal as extremely unlikely
        (posterior -inf), so it is rejected, and records it in the
        'failed_evaluations' of the output. Note that rejecting failures
        samples the posterior restricted to where the model works. If the
        failure probability depends on the parameters, the result is
        biased away from where failures are likely; check
        'failed_evaluations'.
        'checkpoint' stops sampling, saves the state of all chains to
        checkpoint_path, warns, and returns the samples so far (with
        'status': 'incomplete'). Sampling can be continued with
        tinyDA.resume(checkpoint_path).
        'raise' stops and saves in the same way, then raises
        tinyDA.SamplingInterrupted, which holds the path and the samples
        so far, and has the tinyDA.ModelEvaluationError as its cause.
        A failing chain is rolled back to its last complete iteration, so
        the checkpoint never holds an unfinished iteration. In parallel
        mode, failures are not saved yet; sampling stops with the error.
    max_consecutive_failures : int or None, optional
        With on_model_failure='reject', how many model evaluations of a
        chain may fail in a row, on any level, before sampling stops and
        saves as with on_model_failure='checkpoint'. This usually means
        that the model or the computing environment is broken. Ordinary
        rejections do not count, and any successful evaluation resets the
        count. Default is 3. None means there is no limit.
    max_initial_draws : int, optional
        With on_model_failure='reject' and no initial_parameters, how many
        initial points to draw from the prior for each chain until the
        model evaluations work. Default is 10. Initial parameters given by
        the user are never replaced.
    seed : int, list of int or None, optional
        Seed for the random numbers. Each chain gets its own random number
        stream, spawned from the seed with numpy.random.SeedSequence, so
        the same seed gives the same chains in sequential and parallel
        mode, and chain i does not depend on n_chains. The global numpy
        generator is only used to draw a seed if seed is None (default),
        so calling np.random.seed() before tinyDA.sample() still makes a
        run reproducible. The seed that was used is returned as 'seed'.
        Priors with their own random_state, and randomness inside the
        model, are not covered. With the DREAM proposal, parallel chains
        share an archive, so parallel runs are not reproducible.
    checkpoint_path : str, os.PathLike or None, optional
        Where the state of the sampler is saved when sampling stops early
        (see on_model_failure) or periodically (see checkpoint_interval).
        Default is 'tinyDA_checkpoint.pkl' in the working directory. None
        means nothing is saved. No file is written if sampling finishes
        without stopping and checkpoint_interval is None.
    checkpoint_interval : float or None, optional
        If given, the state of the sampler is also saved every
        checkpoint_interval seconds (after the iteration that passes the
        interval), and once more when sampling has finished. This is the
        only protection against the process being killed without warning
        (e.g. SIGKILL at the end of a job's wall time, or a node failure).
        Saving takes time, so choose an interval that is long compared to
        an iteration, e.g. 1800 for a model that runs for minutes. Default
        is None (off). Only for sequential sampling for now.
    handle_signals : bool, optional
        Whether to catch the signals in interrupt_signals while sampling,
        to stop gracefully: the state of the sampler is saved to
        checkpoint_path, and the samples so far are returned with
        'status': 'interrupted' (and a warning), so that sampling can be
        continued with tinyDA.resume(). Pressing Ctrl-C (or sending the
        signal) a second time stops the process at once. The previous
        handlers are restored afterwards. Signals are only caught in the
        main thread, and only for sequential sampling for now. Default is
        True.
    interrupt_signals : dict or None, optional
        The signals to catch, by name, and what to do: 'immediate' stops at
        once, and rolls the iteration in progress back (a model run in
        progress is lost); 'finish_iteration' finishes the iteration in
        progress, then stops. Default is None, which means
        {'SIGINT': 'immediate', 'SIGTERM': 'immediate',
        'SIGUSR1': 'finish_iteration'}: Ctrl-C and the SIGTERM of a job
        scheduler at the end of the wall time stop at once, and SIGUSR1
        can be sent as an early warning, e.g. with SLURM's
        '#SBATCH --signal=B:USR1@600' (then start Python with 'exec' in
        the job script, so that it receives the signal). Note that SIGUSR1
        no longer stops the process while sampling. Signals that the
        platform does not have are skipped.

    Returns
    ----------
    dict
        A dict with keys 'sampler' (which sampler was used, MH or DA),
        'n_chains' (the number of independent MCMC chains),
        'iterations' (the number of MCMC samples in each independent chain),
        'subchain_length' (the Delayed Acceptance subchain length) and
        'chain_1' ... 'chain_n' containing the MCMC samples from each
        independent chain in the form of tinyDA.Link instances. This dict
        can be used as input for tinyDA.to_inference_data() to yield an
        arviz.InferenceData object. The key 'failed_evaluations' holds a
        dict with a list of the failed model evaluations of each chain
        (key: chain index); see tinyDA.failures.FailureTracker. The key
        'seed' holds the seed, which reproduces the run when it is passed
        as seed. If sampling stopped early, the dict holds the samples so
        far (see tinyDA.checkpoint_to_result(), each level cut to its
        shortest chain), with the additional keys 'status' ('incomplete'),
        'iterations_completed', 'iterations_target', 'chain_indices',
        'checkpoint_path' and 'error'. If sampling was interrupted by a
        signal, 'status' is 'interrupted', and 'signal' holds its name.
    """

    if on_model_failure not in ON_MODEL_FAILURE_OPTIONS:
        raise ValueError(
            "on_model_failure must be one of {}, not {!r}.".format(
                ON_MODEL_FAILURE_OPTIONS, on_model_failure
            )
        )
    if max_consecutive_failures is not None and max_consecutive_failures < 1:
        raise ValueError("max_consecutive_failures must be at least 1, or None.")

    if checkpoint_interval is not None and checkpoint_interval < 0:
        raise ValueError("checkpoint_interval must be a number of seconds, or None.")
    interrupt_signals = check_interrupt_signals(interrupt_signals)

    failure_options = _chain_failure_options(
        on_model_failure, max_consecutive_failures, max_initial_draws
    )

    # give each chain its own random number stream. this is the only use of
    # the global numpy generator in tinyDA.sample() (when seed is None).
    seed, rng_states = spawn_chain_states(seed, n_chains)

    if subsampling_rate is not None:
        warnings.warn(
            " subsampling_rate has been deprecated in favour of subchain_length."
        )
        subchain_length = subsampling_rate

    # get the availability flag.
    global ray_is_available

    # put the posterior in a list, so that it can be indexed.
    if not isinstance(posteriors, list):
        posteriors = [posteriors]

    # set the number of levels.
    n_levels = len(posteriors)

    # do not use MultipleTry proposal with parallel sampling, since that will create nested
    # instances in Ray, which will be competing for resources. This can be very slow.
    if ray_is_available:
        if isinstance(proposal, MultipleTry):
            force_sequential = True
            if n_chains > 1:
                warnings.warn(
                    " MultipleTry proposal is not compatible with parallel sampling. Forcing sequential mode...\n"
                )

    # if the proposal is pCN, make sure that the prior is multivariate normal.
    if isinstance(proposal, CrankNicolson) and not isinstance(
        posteriors[0].prior, stats._multivariate.multivariate_normal_frozen
    ):
        raise TypeError(
            "Prior must be of type scipy.stats.multivariate_normal for pCN proposal"
        )

    # check the same if the CrankNicolson is nested in a MultipleTry proposal.
    elif hasattr(proposal, "kernel"):
        if isinstance(proposal.kernel, CrankNicolson) and not isinstance(
            posteriors[0].prior, stats._multivariate.multivariate_normal_frozen
        ):
            raise TypeError(
                "Prior must be of type scipy.stats.multivariate_normal for pCN kernel"
            )

    # if the proposal is PoissonPointProposal, make sure that the prior is PoissonPointProcess.
    if isinstance(proposal, PoissonPointProposal) and not isinstance(
        posteriors[0].prior, PoissonPointProcess
    ):
        raise TypeError(
            "Prior must be tinyDA.PoissonPointProcess for tinyDA.PoissonPointProposal proposal."
        )

    # similarly, if the prior is PoissonPointProcess, make sure that the proposal is PoissonPointProposal.
    if isinstance(posteriors[0].prior, PoissonPointProcess) and not isinstance(
        proposal, PoissonPointProposal
    ):
        raise TypeError(
            "Proposal must be tinyDA.PoissonPointProposal for tinyDA.PoissonPointProcess prior."
        )

    # if proposal is using a shared archive, initialize the shared archive and pass the reference to the proposal
    if isinstance(proposal, SharedArchiveProposal):
        archive_manager = ArchiveManager.remote(chain_count=n_chains)
        proposal.link_archive(archive_manager)


    proposal = [copy.deepcopy(proposal) for i in range(n_chains)]

    # if proposal is using a shared archive, add unique IDs to each prpoposal - allow archive to identify samples
    if isinstance(proposal[0], SharedArchiveProposal):
        for prop_id, prop in enumerate(proposal):
            prop.set_id(prop_id)

    # raise a warning if there are more than two levels (not implemented yet).
    if n_levels > 2 and adaptive_error_model == "state-dependent":
        warnings.warn(
            " A state-dedependent adaptive error model for MLDA has not been implemented yet, defaulting to state-independent AEM..."
        )
        adaptive_error_model = "state-independent"

    if adaptive_error_model == "state-dependent" and subchain_length > 1:
        warnings.warn(
            " Using a state-dependent error model for subchain lengths larger than 1 is not guaranteed to be ergodic. \n"
        )

    # check if the given initial parameters are the right type and size.
    if initial_parameters is not None:
        if type(initial_parameters) == list:
            assert (
                len(initial_parameters) == n_chains
            ), "If list of initial parameters is provided, it must have length n_chains"
        elif type(initial_parameters) == np.ndarray:
            assert (
                posteriors[0].prior.rvs().size == initial_parameters.size
            ), "If an array of initial parameters is provided, it must have the same dimension as the prior"
            initial_parameters = [initial_parameters] * n_chains
        else:
            raise TypeError("Initial paramaters must be list, numpy array or None")
    else:
        # the chains draw their own initial parameters from the prior, so
        # that they can draw again if the model evaluation fails there.
        initial_parameters = [None] * n_chains

    # check if the prior.logpdf() outputs a float
    test_parameters = initial_parameters[0]
    if test_parameters is None:
        # draw from a separate generator, so that the global one and the
        # chains' streams are not affected.
        global_state = np.random.get_state()
        test_parameters = posteriors[0].prior.rvs()
        np.random.set_state(global_state)
    if not isinstance(posteriors[0].prior.logpdf(test_parameters), float):
        raise TypeError(
            "Prior logpdf method must output a float."
        )

    if n_levels > 2:
        if isinstance(subchain_length, list):
            subchain_lengths = subchain_length
        elif isinstance(subchain_length, int):
            subchain_lengths = [subchain_length] * (len(posteriors) - 1)

    sampler = {1: "MH", 2: "DA"}.get(n_levels, "MLDA")
    sequential = not ray_is_available or n_chains == 1 or force_sequential

    # sequential sampling, which can stop and save, see _SequentialRun.
    if sequential:
        settings = {
            "sampler": sampler,
            "levels": n_levels,
            "iterations": iterations,
            "n_chains": n_chains,
            "randomize_subchain_length": randomize_subchain_length,
            "adaptive_error_model": adaptive_error_model,
            "store_coarse_chain": store_coarse_chain,
            "on_model_failure": on_model_failure,
            "max_consecutive_failures": max_consecutive_failures,
            "max_initial_draws": max_initial_draws,
            "checkpoint_path": checkpoint_path,
            "checkpoint_interval": checkpoint_interval,
            "force_sequential": force_sequential,
            "force_progress_bar": force_progress_bar,
            "handle_signals": handle_signals,
            "interrupt_signals": interrupt_signals,
        }
        if sampler == "DA":
            settings["subchain_length"] = subchain_length
        elif sampler == "MLDA":
            settings["subchain_lengths"] = subchain_lengths

        # the chains are built when it is their turn, from these.
        pending = [
            {
                "chain": i,
                "initial_parameters": initial_parameters[i],
                "proposal": proposal[i],
                "rng_state": rng_states[i],
            }
            for i in range(n_chains)
        ]

        run = _SequentialRun(
            posteriors, settings, [None] * n_chains, pending, seed
        )
        return run.run()

    if checkpoint_interval is not None:
        warnings.warn(
            " checkpoint_interval is not supported in parallel mode yet, and is ignored."
        )

    # parallel sampling.
    if sampler == "MH":
        samples = _sample_parallel(
            posteriors,
            proposal,
            iterations,
            n_chains,
            initial_parameters,
            force_progress_bar,
            failure_options,
            rng_states,
        )
    elif sampler == "DA":
        samples = _sample_parallel_da(
            posteriors,
            proposal,
            iterations,
            n_chains,
            initial_parameters,
            subchain_length,
            randomize_subchain_length,
            adaptive_error_model,
            store_coarse_chain,
            force_progress_bar,
            failure_options,
            rng_states,
        )
    else:
        samples = _sample_parallel_mlda(
            posteriors,
            proposal,
            iterations,
            n_chains,
            initial_parameters,
            subchain_lengths,
            randomize_subchain_length,
            adaptive_error_model,
            store_coarse_chain,
            force_progress_bar,
            failure_options,
            rng_states,
        )

    samples["seed"] = seed

    return samples


def _sample_parallel(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    force_progress_bar,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    print("Sampling {} chains in parallel".format(n_chains))

    # create a parallel sampling instance and sample.
    parallel_chain = ParallelChain(
        posteriors[0],
        proposal,
        n_chains,
        initial_parameters,
        **failure_options,
        rng_states=rng_states,
    )
    parallel_chain.sample(iterations, force_progress_bar)

    return _get_result_mh(parallel_chain.chains, iterations)


def _get_result_mh(chains, iterations):
    info = {"sampler": "MH", "n_chains": len(chains), "iterations": iterations + 1}
    samples = {"chain_{}".format(i): chain.chain for i, chain in enumerate(chains)}

    # return the samples.
    return {**info, **samples, **_get_failed_evaluations(chains)}


def _get_failed_evaluations(chains):
    return {
        "failed_evaluations": {
            i: chain.failed_evaluations for i, chain in enumerate(chains)
        }
    }


def _sample_parallel_da(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    subchain_length,
    randomize_subchain_length,
    adaptive_error_model,
    store_coarse_chain,
    force_progress_bar,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    print("Sampling {} chains in parallel".format(n_chains))

    # create a parallel sampling instance and sample.
    parallel_chain = ParallelDAChain(
        posteriors[0],
        posteriors[1],
        proposal,
        subchain_length,
        randomize_subchain_length,
        n_chains,
        initial_parameters,
        adaptive_error_model,
        store_coarse_chain,
        **failure_options,
        rng_states=rng_states,
    )
    parallel_chain.sample(iterations, force_progress_bar)
    chains = parallel_chain.chains

    result = _get_result_da(chains, iterations, subchain_length, store_coarse_chain)

    return result


def _get_result_da(
    chains,
    iterations,
    subchain_length,
    store_coarse_chain,
):

    info = {
        "sampler": "DA",
        "n_chains": len(chains),
        "iterations": iterations + 1,
        "subchain_length": subchain_length,
    }

    # collect the coarse samples.
    if store_coarse_chain:
        chains_coarse = {
            "chain_coarse_{}".format(i): list(
                compress(chain.chain_coarse, chain.is_coarse)
            )
            for i, chain in enumerate(chains)
        }
    else:
        chains_coarse = {
            "chain_coarse_{}".format(i): None for i, chain in enumerate(chains)
        }

    # collect the fine samples.
    chains_fine = {
        "chain_fine_{}".format(i): chain.chain_fine for i, chain in enumerate(chains)
    }

    chains_promoted_coarse = {
        "chain_promoted_coarse_{}".format(i): chain.promoted_coarse
        for i, chain in enumerate(chains)
    }

    # return eveything.
    return {
        **info,
        **chains_coarse,
        **chains_fine,
        **chains_promoted_coarse,
        **_get_failed_evaluations(chains),
    }


def _sample_parallel_mlda(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    subchain_lengths,
    randomize_subchain_length,
    adaptive_error_model,
    store_coarse_chain,
    force_progress_bar,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    levels = len(posteriors)

    print("Sampling {} chains in parallel".format(n_chains))

    # create a parallel sampling instance and sample.
    parallel_chain = ParallelMLDAChain(
        posteriors,
        proposal,
        subchain_lengths,
        randomize_subchain_length,
        n_chains,
        initial_parameters,
        adaptive_error_model,
        store_coarse_chain,
        **failure_options,
        rng_states=rng_states,
    )
    parallel_chain.sample(iterations, force_progress_bar)
    chains = parallel_chain.chains

    result = _get_result_mlda(
        chains, levels, iterations, subchain_lengths, randomize_subchain_length, store_coarse_chain
    )

    return result


def _get_result_mlda(
    chains,
    levels,
    iterations,
    subchain_lengths,
    randomize_subchain_length,
    store_coarse_chain,
):

    info = {
        "sampler": "MLDA",
        "n_chains": len(chains),
        "iterations": iterations + 1,
        "levels": levels,
        "subchain_lengths": subchain_lengths,
        "randomize_subchain_length":randomize_subchain_length,
    }

    # collect and return the samples.
    chains_all = {
        "chain_l{}_{}".format(levels - 1, i): chain.chain
        for i, chain in enumerate(chains)
    }

    # iterate through the different MLDA levels recursively.
    _current = [chain.proposal for chain in chains]
    for i in reversed(range(levels - 1)):
        if store_coarse_chain:
            chains_current = {
                "chain_l{}_{}".format(i, j): list(compress(chain.chain, chain.is_local))
                for j, chain in enumerate(_current)
            }
            promoted_current = {
                "promoted_l{}_{}".format(i, j): chain.promoted
                for j, chain in enumerate(_current)
            }
        else:
            chains_current = {
                "chain_l{}_{}".format(i, j): None for j, chain in enumerate(_current)
            }
            promoted_current = {
                "promoted_l{}_{}".format(i, j): None for j, chain in enumerate(_current)
            }
        chains_all = {**chains_all, **chains_current, **promoted_current}
        _current = [chain.proposal for chain in _current]

    return {**info, **chains_all, **_get_failed_evaluations(chains)}


# --------------------------------------------------------------------------------------------
# sequential runs that can stop, save and be resumed


def _chain_failure_options(on_model_failure, max_consecutive_failures, max_initial_draws):
    """Returns the failure options of the chains for the options of
    tinyDA.sample(): the chains reject failed evaluations, or raise them,
    which stops the run."""

    return {
        "on_model_failure": "reject" if on_model_failure == "reject" else "raise",
        "max_consecutive_failures": max_consecutive_failures,
        "max_initial_draws": max_initial_draws,
    }


def _build_chain(posteriors, settings, entry):
    """Builds a chain that has not been started, from the settings of the
    run and its pending entry (initial parameters, proposal, stream)."""

    options = _chain_failure_options(
        settings["on_model_failure"],
        settings["max_consecutive_failures"],
        settings["max_initial_draws"],
    )

    # a copy, so that the saved proposal stays as it was if the chain cannot
    # be built (e.g. the model fails at the initial parameters).
    proposal = copy.deepcopy(entry["proposal"])
    sampler = settings["sampler"]

    if sampler == "MH":
        return Chain(
            posteriors[0],
            proposal,
            entry["initial_parameters"],
            **options,
            rng_state=entry["rng_state"],
        )
    if sampler == "DA":
        return DAChain(
            posteriors[0],
            posteriors[1],
            proposal,
            settings["subchain_length"],
            settings["randomize_subchain_length"],
            entry["initial_parameters"],
            settings["adaptive_error_model"],
            settings["store_coarse_chain"],
            **options,
            rng_state=entry["rng_state"],
        )
    return MLDAChain(
        posteriors,
        proposal,
        settings["subchain_lengths"],
        settings["randomize_subchain_length"],
        entry["initial_parameters"],
        settings["adaptive_error_model"],
        settings["store_coarse_chain"],
        **options,
        rng_state=entry["rng_state"],
    )


def _complete_result(sampler, settings, chains):
    """The output of tinyDA.sample() for chains that have all finished."""

    iterations = settings["iterations"]
    if sampler == "MH":
        return _get_result_mh(chains, iterations)
    if sampler == "DA":
        return _get_result_da(
            chains, iterations, settings["subchain_length"], settings["store_coarse_chain"]
        )
    return _get_result_mlda(
        chains,
        settings["levels"],
        iterations,
        settings["subchain_lengths"],
        settings["randomize_subchain_length"],
        settings["store_coarse_chain"],
    )


class _SequentialRun:
    """Samples the chains of a run one after another. If a chain stops
    because a model evaluation failed, the state of all chains is saved to
    a checkpoint, from which tinyDA.resume() continues. Optionally, the
    state is also saved periodically.

    Attributes
    ----------
    posteriors : list
        The posteriors, coarsest first.
    settings : dict
        The settings of the run (see tinyDA.sample()).
    chains : list
        The chain objects, None for chains that have not been started.
    pending : list
        For each chain that has not been started, a dict with its index
        ('chain'), 'initial_parameters', 'proposal' and 'rng_state'.
    seed :
        The seed of the run.
    """

    def __init__(self, posteriors, settings, chains, pending, seed):
        self.posteriors = posteriors
        self.settings = settings
        self.chains = chains
        self.pending = pending
        self.seed = seed
        self.saved = False
        self._last_save = time.monotonic()

    @property
    def checkpoint_path(self):
        return self.settings.get("checkpoint_path")

    @property
    def checkpoint_interval(self):
        if self.checkpoint_path is None:
            return None
        return self.settings.get("checkpoint_interval")

    def save(self, failed_chain=None, error=None):
        if self.checkpoint_path is None:
            return None
        path = save_checkpoint(
            self.checkpoint_path,
            self.chains,
            iterations=self.settings["iterations"],
            pending=self.pending,
            settings=self.settings,
            failed_chain=failed_chain,
            error=error,
            seed=self.seed,
            posteriors=self.posteriors,
        )
        self.saved = True
        self._last_save = time.monotonic()
        return path

    def _save_periodically(self, chain):
        if time.monotonic() - self._last_save >= self.checkpoint_interval:
            self.save()

    def run(self):
        """Samples all chains to the target number of iterations, and
        returns the output of tinyDA.sample(). Signals are caught while
        sampling (see tinyDA.interrupt)."""

        with GracefulInterrupt(
            self.settings.get("interrupt_signals"),
            self.settings.get("handle_signals", True),
        ) as interrupt:
            self.interrupt = interrupt
            self.current = None
            try:
                return self._run()
            except Interrupted as stop:
                return self.interrupted(stop)

    def _after_iteration(self, chain):
        # called by the chains after each complete iteration.
        self.interrupt.check()
        if self.checkpoint_interval is not None:
            self._save_periodically(chain)

    def _run(self):
        iterations = self.settings["iterations"]
        n_chains = len(self.chains)

        for i in range(n_chains):
            chain = self.chains[i]
            if chain is not None and iterations_completed(chain) >= iterations:
                continue

            # a signal asked to stop: chains that have not started stay pending.
            self.interrupt.check()
            self.current = i

            print("Sampling chain {}/{}".format(i + 1, n_chains))

            if chain is None:
                entry = next(entry for entry in self.pending if entry["chain"] == i)
                try:
                    chain = _build_chain(self.posteriors, self.settings, entry)
                except ModelEvaluationError as error:
                    raise_if_interrupted(error)
                    return self.stop(i, error)
                self.chains[i] = chain
                self.pending.remove(entry)

            remaining = iterations - iterations_completed(chain)
            if remaining > 0:
                try:
                    chain.sample(remaining, callback=self._after_iteration)
                except ModelEvaluationError as error:
                    raise_if_interrupted(error)
                    return self.stop(i, error)

        self.current = None

        # a periodic checkpoint is brought up to date, so that it does not
        # look unfinished.
        if self.checkpoint_interval is not None:
            self.save()

        result = _complete_result(self.settings["sampler"], self.settings, self.chains)
        result["seed"] = self.seed
        return result

    def interrupted(self, stop):
        """Saves the state after a signal stopped sampling, and warns and
        returns the samples so far, with 'status': 'interrupted'."""

        # the chain that was sampling has been rolled back, or has finished
        # its iteration. Its failure is not a failure of the model.
        if self.current is not None and self.chains[self.current] is not None:
            self.chains[self.current].failure = None

        path = self.save(self.current, stop)
        result = self._partial_result(path, None)
        result["status"] = "interrupted"
        result["signal"] = stop.signal_name

        message = "Sampling was {}.".format(stop)
        if path is not None:
            message += (
                " The state of the sampler was saved to {}; continue with "
                "tinyDA.resume({!r}).".format(path, os.fspath(path))
            )
        warnings.warn(message)
        return result

    def _partial_result(self, path, error):
        if any(chain is not None for chain in self.chains):
            result = checkpoint_to_result(
                {
                    "sampler": self.settings["sampler"],
                    "settings": self.settings,
                    "chains": self.chains,
                    "seed": self.seed,
                }
            )
        else:
            # no chain could be started.
            result = {
                "sampler": self.settings["sampler"],
                "n_chains": 0,
                "failed_evaluations": {},
                "status": "incomplete",
                "iterations_completed": [0] * len(self.chains),
                "iterations_target": self.settings["iterations"],
                "chain_indices": [],
                "seed": self.seed,
            }
        result["checkpoint_path"] = path
        result["error"] = error
        return result

    def stop(self, failed_chain, error):
        """Saves the state after chain failed_chain stopped with the given
        error, and warns and returns the samples so far, or raises
        tinyDA.SamplingInterrupted (on_model_failure='raise')."""

        path = self.save(failed_chain, error)

        result = self._partial_result(path, error)

        message = "Sampling stopped: chain {} failed ({}: {}).".format(
            failed_chain, type(error).__name__, error
        )
        if path is not None:
            message += (
                " The state of the sampler was saved to {}; continue with "
                "tinyDA.resume({!r}).".format(path, os.fspath(path))
            )

        if self.settings["on_model_failure"] == "raise":
            raise SamplingInterrupted(message, path, result) from error

        warnings.warn(message)
        return result


class _Keep:
    def __repr__(self):
        return "<as saved>"


# default of the arguments of tinyDA.resume() that keep the saved setting.
_KEEP = _Keep()


def resume(
    checkpoint,
    posteriors=None,
    iterations=None,
    restore_rng=True,
    seed=None,
    on_model_failure=None,
    max_consecutive_failures=_KEEP,
    checkpoint_path=_KEEP,
    checkpoint_interval=_KEEP,
    handle_signals=_KEEP,
    interrupt_signals=_KEEP,
):
    """Continues sampling from a checkpoint, written by tinyDA.sample() when
    sampling stopped early (or periodically), or by tinyDA.save_checkpoint().
    The chains continue exactly where they stopped: with the same samples,
    the same (adapted) proposals and error models, and the same random
    number streams, so the result is the same as if sampling had never
    stopped, provided the failure does not happen again.

    Parameters
    ----------
    checkpoint : str, os.PathLike or dict
        The checkpoint file, or a checkpoint loaded by
        tinyDA.load_checkpoint().
    posteriors : list, tinyDA.Posterior or None, optional
        The posteriors, coarsest first, as passed to tinyDA.sample(). They
        replace the saved ones, e.g. to fix a model, and are needed if a
        posterior could not be saved. The state of adaptive error models
        is carried over. Default is None, which uses the saved posteriors.
    iterations : int or None, optional
        The number of iterations each chain should have in the end. Default
        is None, which keeps the target of the run.
    restore_rng : bool, optional
        If True (default), the chains continue their saved random number
        streams, so the failed proposal is proposed again. If False, the
        chains that have not finished get new streams (from seed), e.g. if
        the model fails at that proposal every time.
    seed : int, list of int or None, optional
        The seed of the new streams if restore_rng is False.
    on_model_failure : str or None, optional
        See tinyDA.sample(). Default is None, which keeps the setting of the
        run.
    max_consecutive_failures : int or None, optional
        See tinyDA.sample(). Default is the setting of the run. The count
        of failures in a row starts again from 0.
    checkpoint_path : str, os.PathLike or None, optional
        Where to save if sampling stops again. Default is the checkpoint
        file that is resumed, or the setting of the run if a loaded
        checkpoint is given.
    checkpoint_interval : float or None, optional
        See tinyDA.sample(). Default is the setting of the run.
    handle_signals : bool, optional
        See tinyDA.sample(). Default is the setting of the run.
    interrupt_signals : dict or None, optional
        See tinyDA.sample(). Default is the setting of the run.

    Returns
    ----------
    dict
        The output of tinyDA.sample(), for all chains.
    """

    if isinstance(checkpoint, dict):
        if posteriors is not None:
            raise ValueError(
                "To give posteriors, pass the path of the checkpoint, not a loaded checkpoint."
            )
        path = None
    else:
        path = checkpoint
        checkpoint = load_checkpoint(path, posteriors=posteriors)

    if checkpoint["missing_posteriors"]:
        raise ValueError(
            "The posterior(s) of level(s) {} could not be saved in the checkpoint. "
            "Pass all posteriors to tinyDA.resume(), coarsest first.".format(
                checkpoint["missing_posteriors"]
            )
        )

    settings = dict(checkpoint["settings"])
    chains = list(checkpoint["chains"])
    pending = list(checkpoint["pending"])
    sampler = checkpoint["sampler"]

    # settings that tinyDA.save_checkpoint() could not read from the chains.
    started = [chain for chain in chains if chain is not None]
    settings.setdefault("on_model_failure", "reject")
    settings.setdefault("max_consecutive_failures", 3)
    settings.setdefault("max_initial_draws", 10)
    settings.setdefault("checkpoint_path", DEFAULT_CHECKPOINT_PATH)
    settings.setdefault("checkpoint_interval", None)
    if settings.get("iterations") is None and iterations is None:
        raise ValueError("The checkpoint has no target number of iterations; pass iterations.")

    # new settings.
    if iterations is not None:
        settings["iterations"] = iterations
    if on_model_failure is not None:
        if on_model_failure not in ON_MODEL_FAILURE_OPTIONS:
            raise ValueError(
                "on_model_failure must be one of {}, not {!r}.".format(
                    ON_MODEL_FAILURE_OPTIONS, on_model_failure
                )
            )
        settings["on_model_failure"] = on_model_failure
    if max_consecutive_failures is not _KEEP:
        if max_consecutive_failures is not None and max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1, or None.")
        settings["max_consecutive_failures"] = max_consecutive_failures
    if checkpoint_path is not _KEEP:
        settings["checkpoint_path"] = checkpoint_path
    elif path is not None:
        settings["checkpoint_path"] = path
    if checkpoint_interval is not _KEEP:
        settings["checkpoint_interval"] = checkpoint_interval
    settings.setdefault("handle_signals", True)
    settings.setdefault("interrupt_signals", None)
    if handle_signals is not _KEEP:
        settings["handle_signals"] = handle_signals
    if interrupt_signals is not _KEEP:
        settings["interrupt_signals"] = interrupt_signals
    settings["interrupt_signals"] = check_interrupt_signals(settings["interrupt_signals"])

    # the posteriors, coarsest first, for the chains that are not started.
    if posteriors is None:
        posteriors = checkpoint.get("posteriors")
        if posteriors is None and started:
            posteriors = get_posteriors(started[0])
    elif not isinstance(posteriors, (list, tuple)):
        posteriors = [posteriors]
    if posteriors is None:
        raise ValueError("The checkpoint has no posteriors; pass them to tinyDA.resume().")
    posteriors = list(posteriors)

    for chain in started:
        _check_resumable(chain)

    # the chains continue, as far as the failure handling goes, as new.
    options = _chain_failure_options(
        settings["on_model_failure"],
        settings["max_consecutive_failures"],
        settings["max_initial_draws"],
    )
    for chain in started:
        chain.failure = None
        chain.failures.on_model_failure = options["on_model_failure"]
        chain.failures.max_consecutive_failures = options["max_consecutive_failures"]
        chain.failures.consecutive_failures = 0
        chain.failures.recent_failures = []

    # new random number streams.
    if not restore_rng:
        _, states = spawn_chain_states(seed, len(chains))
        for i, chain in enumerate(chains):
            if chain is not None and iterations_completed(chain) < settings["iterations"]:
                chain._rng_state = states[i]
        for entry in pending:
            entry["rng_state"] = states[entry["chain"]]

    run = _SequentialRun(posteriors, settings, chains, pending, checkpoint.get("seed"))
    return run.run()


def _check_resumable(chain):
    """Proposals that use Ray (MultipleTry, DREAM) lose their connections
    in a checkpoint. Reconnecting them is not supported yet."""

    proposal = chain.proposal
    while hasattr(proposal, "is_local"):  # MLDA levels
        proposal = proposal.proposal

    if isinstance(getattr(proposal, "posteriors", None), list) and None in proposal.posteriors:
        raise NotImplementedError(
            "Resuming a chain with a MultipleTry proposal is not supported yet."
        )
    if hasattr(proposal, "archive_reference") and proposal.archive_reference is None:
        raise NotImplementedError(
            "Resuming a chain with a DREAM proposal is not supported yet."
        )
