# external imports
import copy
import warnings
from itertools import compress
import scipy.stats as stats

# internal imports
from .chain import *
from .proposal import *
from .distributions import *
from .failures import ON_MODEL_FAILURE_OPTIONS
from .rng import spawn_chain_states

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
        likelihood raises an exception or is NaN. 'reject' (default)
        treats the proposal as extremely unlikely (posterior -inf), so it
        is rejected, and records it in the 'failed_evaluations' of the
        output. 'raise' stops sampling with tinyDA.ModelEvaluationError.
        Note that rejecting failures samples the posterior restricted to
        where the model works. If the failure probability depends on the
        parameters, the result is biased away from where failures are
        likely; check 'failed_evaluations'.
    max_consecutive_failures : int or None, optional
        With on_model_failure='reject', how many model evaluations of a
        chain may fail in a row, on any level, before sampling stops with
        tinyDA.ConsecutiveFailuresError. This usually means that the model
        or the computing environment is broken. Ordinary rejections do not
        count, and any successful evaluation resets the count. Default is
        3. None means there is no limit.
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
        as seed.
    """

    if on_model_failure not in ON_MODEL_FAILURE_OPTIONS:
        raise ValueError(
            "on_model_failure must be one of {}, not {!r}.".format(
                ON_MODEL_FAILURE_OPTIONS, on_model_failure
            )
        )
    if max_consecutive_failures is not None and max_consecutive_failures < 1:
        raise ValueError("max_consecutive_failures must be at least 1, or None.")

    failure_options = {
        "on_model_failure": on_model_failure,
        "max_consecutive_failures": max_consecutive_failures,
        "max_initial_draws": max_initial_draws,
    }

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

    # start the appropriate sampling algorithm.
    # "vanilla" MCMC
    if n_levels == 1:
        # sequential sampling.
        if not ray_is_available or n_chains == 1 or force_sequential:
            samples = _sample_sequential(
                posteriors,
                proposal,
                iterations,
                n_chains,
                initial_parameters,
                failure_options,
                rng_states,
            )
        # parallel sampling.
        else:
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

    # delayed acceptance MCMC.
    elif n_levels == 2:
        # sequential sampling.
        if not ray_is_available or n_chains == 1 or force_sequential:
            samples = _sample_sequential_da(
                posteriors,
                proposal,
                iterations,
                n_chains,
                initial_parameters,
                subchain_length,
                randomize_subchain_length,
                adaptive_error_model,
                store_coarse_chain,
                failure_options,
                rng_states,
            )
        # parallel sampling.
        else:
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

    elif n_levels > 2:
        if isinstance(subchain_length, list):
            subchain_lengths = subchain_length
        elif isinstance(subchain_length, int):
            subchain_lengths = [subchain_length] * (len(posteriors) - 1)

        # sequential sampling.
        if not ray_is_available or n_chains == 1 or force_sequential:
            samples = _sample_sequential_mlda(
                posteriors,
                proposal,
                iterations,
                n_chains,
                initial_parameters,
                subchain_lengths,
                randomize_subchain_length,
                adaptive_error_model,
                store_coarse_chain,
                failure_options,
                rng_states,
            )
        # parallel sampling.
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


def _sample_sequential(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    # initialise the chains and sample, sequentially.
    chains = []
    for i in range(n_chains):
        print("Sampling chain {}/{}".format(i + 1, n_chains))
        chains.append(
            Chain(
                posteriors[0],
                proposal[i],
                initial_parameters[i],
                **failure_options,
                rng_state=rng_states[i],
            )
        )
        chains[i].sample(iterations)

    return _get_result_mh(chains, iterations)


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


def _sample_sequential_da(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    subchain_length,
    randomize_subchain_length,
    adaptive_error_model,
    store_coarse_chain,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    # initialise the chains and sample, sequentially.
    chains = []
    for i in range(n_chains):
        print("Sampling chain {}/{}".format(i + 1, n_chains))
        chains.append(
            DAChain(
                posteriors[0],
                posteriors[1],
                proposal[i],
                subchain_length,
                randomize_subchain_length,
                initial_parameters[i],
                adaptive_error_model,
                store_coarse_chain,
                **failure_options,
                rng_state=rng_states[i],
            )
        )
        chains[i].sample(iterations)

    result = _get_result_da(chains, iterations, subchain_length, store_coarse_chain)

    return result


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


def _sample_sequential_mlda(
    posteriors,
    proposal,
    iterations,
    n_chains,
    initial_parameters,
    subchain_lengths,
    randomize_subchain_length,
    adaptive_error_model,
    store_coarse_chain,
    failure_options,
    rng_states,
):
    """Helper function for tinyDA.sample()"""

    levels = len(posteriors)

    # initialise the chains and sample, sequentially.
    chains = []
    for i in range(n_chains):
        print("Sampling chain {}/{}".format(i + 1, n_chains))
        chains.append(
            MLDAChain(
                posteriors,
                proposal[i],
                subchain_lengths,
                randomize_subchain_length,
                initial_parameters[i],
                adaptive_error_model,
                store_coarse_chain,
                **failure_options,
                rng_state=rng_states[i],
            )
        )
        chains[i].sample(iterations)

    result = _get_result_mlda(
        chains, levels, iterations, subchain_lengths, randomize_subchain_length, store_coarse_chain
    )

    return result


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
