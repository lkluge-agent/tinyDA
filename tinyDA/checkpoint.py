"""Saving and loading the state of a sampler.

A checkpoint holds the chain objects, as they were after their last
complete iteration, with all their lists of links, their (adapted)
proposals, adaptive error models, failure records and random number
streams. Sampling can be continued from it exactly where it stopped.

File format
-----------
The file is a pickle of a small dict (see _FORMAT) with:

* 'posteriors': the posteriors, pickled on their own. A posterior that
  cannot be pickled (e.g. a model with an open connection or a lock) is
  left out, with a warning; it must then be given again when resuming.
* 'body': the rest of the checkpoint (chains, settings, ...), pickled in a
  single pass, so that links shared between lists and levels stay shared
  after loading. In the body, posteriors are stored as references to the
  'posteriors' entry, Ray handles (actors, object refs) are stored as None,
  since they belong to a Ray session, and exceptions that cannot be pickled
  are replaced by a SavedError with their message.

cloudpickle is used when it is available (it comes with Ray), so that
models and likelihoods defined in a script or notebook (lambdas, local
functions and classes) can be saved. Loading such a checkpoint then also
needs cloudpickle (or Ray).

The file is written atomically: to path + '.tmp' first, which then replaces
path, so an existing checkpoint is never left half-written.
"""

import copy
import io
import os
import pickle
import traceback
import warnings

from .posterior import Posterior

try:
    import cloudpickle as _pickler_module
except ModuleNotFoundError:
    try:
        import ray.cloudpickle as _pickler_module
    except ModuleNotFoundError:
        _pickler_module = pickle


_FORMAT = "tinyDA-checkpoint"
_FORMAT_VERSION = 1


# --------------------------------------------------------------------------------------------
# placeholders


class MissingPosterior:
    """Placeholder for a posterior that could not be saved in a checkpoint.
    It must be replaced by passing the posteriors again when resuming."""

    def __init__(self, key, levels=(), reason=""):
        self.key = key
        self.levels = tuple(levels)
        self.reason = reason

    def __getattr__(self, name):
        raise AttributeError(
            "The posterior of level(s) {} was not saved in the checkpoint ({}). "
            "Pass the posteriors to tinyDA.resume().".format(
                list(self.__dict__.get("levels", ())), self.__dict__.get("reason", "")
            )
        )

    def __repr__(self):
        return "MissingPosterior(levels={})".format(list(self.levels))


class SavedError(Exception):
    """Stands in for an exception that could not be pickled. Its message is
    the type and message of the original exception."""

    def __init__(self, message, traceback=""):
        super().__init__(message)
        self.message = message
        self.traceback = traceback

    def __reduce__(self):
        return (self.__class__, (self.message, self.traceback))

    def __str__(self):
        return self.message


# --------------------------------------------------------------------------------------------
# what a chain holds


def get_sampler_name(chain):
    """Returns 'MH', 'DA' or 'MLDA' for a chain object."""

    from .chain import Chain, DAChain, MLDAChain

    if isinstance(chain, MLDAChain):
        return "MLDA"
    if isinstance(chain, DAChain):
        return "DA"
    if isinstance(chain, Chain):
        return "MH"
    raise TypeError("Not a tinyDA chain: {!r}".format(chain))


def get_levels(chain):
    """Returns the objects of each level of a chain, coarsest first: the
    chain itself for MH, and the MLDA levels and the chain for MLDA. For
    DA, the chain is returned for both levels."""

    from .proposal import MLDA

    sampler = get_sampler_name(chain)
    if sampler == "MH":
        return [chain]
    if sampler == "DA":
        return [chain, chain]
    levels = [chain]
    current = chain.proposal
    while isinstance(current, MLDA):
        levels.append(current)
        current = current.proposal
    return levels[::-1]


def get_posteriors(chain):
    """Returns the posteriors of a chain, coarsest first."""

    sampler = get_sampler_name(chain)
    if sampler == "MH":
        return [chain.posterior]
    if sampler == "DA":
        return [chain.posterior_coarse, chain.posterior_fine]
    return [level.posterior for level in get_levels(chain)]


def get_settings(chain):
    """Returns the settings of a chain that are needed to build the output
    of tinyDA.sample() from it."""

    sampler = get_sampler_name(chain)
    settings = {"sampler": sampler, "levels": len(get_posteriors(chain))}
    if sampler == "DA":
        settings.update(
            subchain_length=chain.subchain_length,
            randomize_subchain_length=chain.randomize_subchain_length,
            adaptive_error_model=chain.adaptive_error_model,
            store_coarse_chain=chain.store_coarse_chain,
        )
    elif sampler == "MLDA":
        settings.update(
            subchain_lengths=[level.subchain_length for level in get_levels(chain)[1:]],
            randomize_subchain_length=chain.randomize_subchain_length,
            adaptive_error_model=chain.adaptive_error_model,
            store_coarse_chain=chain.store_coarse_chain,
        )
    return settings


def iterations_completed(chain):
    """Returns the number of iterations a chain has completed (its finest
    chain, without the initial link)."""

    if chain is None:
        return 0
    if get_sampler_name(chain) == "DA":
        return len(chain.chain_fine) - 1
    return len(chain.chain) - 1


# --------------------------------------------------------------------------------------------
# pickling


def _is_ray_handle(obj):
    cls = type(obj)
    return cls.__module__.startswith("ray") and cls.__name__ in (
        "ActorHandle",
        "ObjectRef",
    )


def _format_error(error):
    return "{}: {}".format(type(error).__name__, error)


def _format_traceback(error):
    if error is None:
        return ""
    if error.__traceback__ is None:
        # e.g. an error from a Ray actor, which sends its traceback as text.
        return getattr(error, "_tinyDA_traceback", "")
    return "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )


class _CheckpointPickler(_pickler_module.Pickler):
    """Pickles the body of a checkpoint, with references for the posteriors
    and placeholders for what cannot be saved."""

    def __init__(self, file, posterior_keys):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.posterior_keys = posterior_keys
        self.errors = {}

    def persistent_id(self, obj):
        if isinstance(obj, Posterior):
            key = self.posterior_keys.setdefault(id(obj), (len(self.posterior_keys), obj))
            return ("posterior", key[0])
        if _is_ray_handle(obj):
            return ("ray_handle",)
        if isinstance(obj, BaseException):
            return self._persistent_error(obj)
        return None

    def _persistent_error(self, error):
        if id(error) not in self.errors:
            try:
                # some exceptions only fail when they are loaded, e.g. if
                # they need more arguments than they pass to Exception.
                pickle.loads(_pickler_module.dumps(error))
                self.errors[id(error)] = None
            except Exception:
                self.errors[id(error)] = (
                    "error",
                    _format_error(error),
                    _format_traceback(error),
                )
        return self.errors[id(error)]


class _CheckpointUnpickler(pickle.Unpickler):
    def __init__(self, file, posteriors):
        super().__init__(file)
        self.posteriors = posteriors

    def persistent_load(self, pid):
        kind = pid[0]
        if kind == "posterior":
            return self.posteriors[pid[1]]
        if kind == "ray_handle":
            return None
        if kind == "error":
            return SavedError(pid[1], pid[2])
        raise pickle.UnpicklingError("Unknown reference in checkpoint: {!r}".format(pid))


def _dump_posteriors(posteriors):
    """Pickles the posteriors: all together, so that what they share (e.g.
    the prior) stays shared, or else one by one. Returns the pickled
    posteriors and, for each one that could not be pickled, the reason."""

    try:
        return {"all": _pickler_module.dumps(posteriors)}, {}
    except Exception:
        pass

    blobs, failures = {}, {}
    for key, posterior in enumerate(posteriors):
        try:
            blobs[key] = _pickler_module.dumps(posterior)
        except Exception as error:
            failures[key] = _format_error(error)
    return blobs, failures


def _load_posteriors(blobs, n_posteriors, info):
    if "all" in blobs:
        return list(pickle.loads(blobs["all"]))
    posteriors = []
    for key in range(n_posteriors):
        if key in blobs:
            posteriors.append(pickle.loads(blobs[key]))
        else:
            posteriors.append(
                MissingPosterior(key, info[key]["levels"], info[key]["reason"])
            )
    return posteriors


def likelihood_states(posteriors):
    """Returns shallow copies of the attributes of the likelihoods of the
    given posteriors that have an adaptive error model (a set_bias()
    method), and None for the others. set_likelihood_states() puts them
    back. tinyDA replaces the bias when it changes, rather than changing it
    in place, so shallow copies are enough."""

    states = []
    for posterior in posteriors or []:
        likelihood = getattr(posterior, "likelihood", None)
        if callable(getattr(likelihood, "set_bias", None)):
            states.append(dict(likelihood.__dict__))
        else:
            states.append(None)
    return states


def set_likelihood_states(posteriors, states):
    """Puts back the states returned by likelihood_states()."""

    for posterior, state in zip(posteriors or [], states or []):
        if state is not None:
            posterior.likelihood.__dict__.clear()
            posterior.likelihood.__dict__.update(state)


def set_chain_biases(chain, biases):
    """Puts back the saved state of the adaptive error model of each level
    of a chain in its likelihoods: the attributes of the likelihood (see
    likelihood_states()), or, from older checkpoints, the arguments of
    set_bias()."""

    for posterior, bias in zip(get_posteriors(chain), biases or []):
        likelihood = getattr(posterior, "likelihood", None)
        if bias is None or not callable(getattr(likelihood, "set_bias", None)):
            continue
        if isinstance(bias, dict):
            # the whole state: set_bias() does not always compute everything
            # again (e.g. the inverse covariance), so the arguments alone
            # would not give the same likelihood.
            likelihood.__dict__.clear()
            likelihood.__dict__.update(bias)
        else:
            likelihood.set_bias(*bias)


def _get_likelihood_bias(posterior):
    """Returns the arguments of the last set_bias() call of the likelihood
    of a posterior (the state of an adaptive error model), or None."""

    likelihood = getattr(posterior, "likelihood", None)
    if not callable(getattr(likelihood, "set_bias", None)):
        return None
    if hasattr(likelihood, "get_bias"):
        return tuple(likelihood.get_bias())
    if hasattr(likelihood, "bias") and hasattr(likelihood, "cov_bias"):
        return (likelihood.bias, likelihood.cov_bias)
    return None


# --------------------------------------------------------------------------------------------
# public interface


def save_checkpoint(
    path,
    chains,
    iterations=None,
    pending=None,
    settings=None,
    failed_chain=None,
    error=None,
    seed=None,
    dream_archive=None,
    posteriors=None,
    fresh_likelihoods=None,
):
    """Saves the state of a sampler to a file, from which sampling can be
    resumed.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write. An existing file is replaced, atomically.
    chains : list
        The chain objects (tinyDA.Chain, tinyDA.DAChain or
        tinyDA.MLDAChain), as they are after their last complete iteration.
        None for a chain that has not been started yet.
    iterations : int or None, optional
        The number of iterations each chain should complete in the end.
    pending : list or None, optional
        For each chain that has not been started (None in chains), a dict
        with what is needed to start it, e.g. its 'initial_parameters',
        'proposal' and 'rng_state'. Default is None.
    settings : dict or None, optional
        The settings of the run (see tinyDA.sample()). Settings that can be
        read from the chains (sampler, levels, subchain lengths, ...) are
        added.
    failed_chain : int or None, optional
        The index of the chain that stopped the run.
    error : BaseException or None, optional
        The error that stopped the run. Default is the failure of
        failed_chain, if any.
    seed : optional
        The seed of the run (as returned by tinyDA.sample()).
    dream_archive : optional
        The contents of the shared archive of the DREAM proposal.
    posteriors : list or None, optional
        The posteriors of the run, coarsest first, for the chains that have
        not been started. Default is None, which uses those of the first
        started chain.
    fresh_likelihoods : list or None, optional
        The state of the likelihoods of the run's posteriors before any
        chain was built (see likelihood_states()), from which chains that
        have not been started start.

    Returns
    -------
    str
        The path of the written file.
    """

    from . import __version__

    started = [chain for chain in chains if chain is not None]
    if not started and not pending:
        raise ValueError("There is nothing to save: no chain has been started.")
    if posteriors is None and started:
        posteriors = get_posteriors(started[0])
    if posteriors is not None and not isinstance(posteriors, (list, tuple)):
        posteriors = [posteriors]
    n_levels = len(posteriors) if posteriors is not None else None

    all_settings = get_settings(started[0]) if started else {}
    all_settings.update(settings or {})
    all_settings["n_chains"] = len(chains)
    if iterations is not None:
        all_settings["iterations"] = iterations

    if error is None and failed_chain is not None and chains[failed_chain] is not None:
        error = getattr(chains[failed_chain], "failure", None)

    body = {
        "sampler": all_settings.get("sampler"),
        "settings": all_settings,
        "chains": list(chains),
        "pending": pending or [],
        "failed_chain": failed_chain,
        "error": _format_error(error) if error is not None else None,
        "traceback": _format_traceback(error),
        "seed": seed,
        "dream_archive": dream_archive,
        "posteriors": list(posteriors) if posteriors is not None else None,
        "fresh_likelihoods": fresh_likelihoods,
        # the state of the adaptive error model of each chain, which is kept
        # in the likelihoods; chains can share posteriors, so the state is
        # set again for each chain before it continues.
        "chain_biases": {
            i: likelihood_states(get_posteriors(chain))
            for i, chain in enumerate(chains)
            if chain is not None
        },
    }

    # register the posteriors of each level first, so that their levels are
    # known.
    posterior_keys = {}
    levels = {}
    for level_posteriors in [posteriors or []] + [get_posteriors(chain) for chain in started]:
        for level, posterior in enumerate(level_posteriors):
            if isinstance(posterior, Posterior):
                key = posterior_keys.setdefault(
                    id(posterior), (len(posterior_keys), posterior)
                )[0]
                levels.setdefault(key, set()).add(level)

    buffer = io.BytesIO()
    _CheckpointPickler(buffer, posterior_keys).dump(body)

    posteriors = [posterior for _, posterior in sorted(posterior_keys.values(), key=lambda item: item[0])]
    blobs, failures = _dump_posteriors(posteriors)
    info = {
        key: {"levels": sorted(levels.get(key, ())), "reason": failures.get(key, "")}
        for key in range(len(posteriors))
    }
    if failures:
        warnings.warn(
            "The posterior(s) of level(s) {} could not be saved in the checkpoint "
            "({}). Pass the posteriors to tinyDA.resume() to continue.".format(
                sorted({level for key in failures for level in info[key]["levels"]}),
                "; ".join(sorted(set(failures.values()))),
            )
        )

    container = {
        "n_levels": n_levels,
        "likelihood_biases": {
            key: _get_likelihood_bias(posterior) for key, posterior in enumerate(posteriors)
        },
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "version": __version__,
        "n_posteriors": len(posteriors),
        "posterior_info": info,
        "posteriors": blobs,
        "body": buffer.getvalue(),
    }

    path = os.fspath(path)
    temporary = path + ".tmp"
    try:
        with open(temporary, "wb") as file:
            pickle.dump(container, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

    return path


def load_checkpoint(path, posteriors=None, apply_biases=True):
    """Loads a checkpoint written by tinyDA.save_checkpoint() (or by
    tinyDA.sample() when sampling stopped).

    Parameters
    ----------
    path : str or os.PathLike
        The checkpoint file.
    posteriors : list, tinyDA.Posterior or None, optional
        Posteriors to use instead of the saved ones, coarsest first, as
        passed to tinyDA.sample(). They are needed if a posterior could not
        be saved. Default is None, which uses the saved posteriors.
    apply_biases : bool, optional
        Whether to set the bias of adaptive error models in the given
        posteriors (that of the last chain, if they are shared). Default is
        True. tinyDA.resume() sets it for each chain instead.

    Returns
    -------
    dict
        The checkpoint, with keys 'version' (of tinyDA that wrote it),
        'posteriors' (of the run, coarsest first),
        'sampler' ('MH', 'DA' or 'MLDA'), 'settings', 'chains' (the chain
        objects, None for chains that were not started), 'pending' (what
        is needed to start those), 'failed_chain', 'error' and 'traceback'
        (of the error that stopped the run, as text), 'seed',
        'dream_archive', 'iterations_completed' (per chain), 'proposals'
        (the adaptive state of each chain's proposal, see
        get_adaptive_state()) and 'missing_posteriors' (the levels whose
        posterior was not saved, and was not given).
    """

    with open(path, "rb") as file:
        container = pickle.load(file)

    if not isinstance(container, dict) or container.get("format") != _FORMAT:
        raise ValueError("{} is not a tinyDA checkpoint.".format(path))
    if container["format_version"] > _FORMAT_VERSION:
        raise ValueError(
            "{} was written by a newer version of tinyDA ({}).".format(
                path, container["version"]
            )
        )

    info = container["posterior_info"]
    n_posteriors = container["n_posteriors"]

    if posteriors is None:
        loaded = _load_posteriors(container["posteriors"], n_posteriors, info)
    else:
        if not isinstance(posteriors, (list, tuple)):
            posteriors = [posteriors]
        n_levels = container.get("n_levels") or 1 + max(
            (level for key in info for level in info[key]["levels"]), default=0
        )
        if len(posteriors) != n_levels:
            raise ValueError(
                "The checkpoint has {} level(s), but {} posterior(s) were given.".format(
                    n_levels, len(posteriors)
                )
            )
        loaded = []
        for key in range(n_posteriors):
            key_levels = info[key]["levels"]
            if key_levels:
                loaded.append(posteriors[key_levels[0]])
            else:
                loaded.append(
                    MissingPosterior(key, (), "not the posterior of a level")
                )

        # the state of the adaptive error models is kept in the likelihoods
        # (the bias), which were replaced, so it is set again.
        biases = container.get("likelihood_biases", {}) if apply_biases else {}
        for key, bias in biases.items():
            likelihood = getattr(loaded[key], "likelihood", None)
            if bias is not None and callable(getattr(likelihood, "set_bias", None)):
                likelihood.set_bias(*bias)

    body = _CheckpointUnpickler(io.BytesIO(container["body"]), loaded).load()

    missing = sorted(
        {
            level
            for posterior in loaded
            if isinstance(posterior, MissingPosterior)
            for level in posterior.levels
        }
    )

    chains = body["chains"]
    body["version"] = container["version"]
    body["iterations_completed"] = [iterations_completed(chain) for chain in chains]
    body["proposals"] = [
        _adaptive_state(chain.proposal) if chain is not None else None
        for chain in chains
    ]
    body["missing_posteriors"] = missing
    body["posteriors_given"] = posteriors is not None

    return body


def _adaptive_state(proposal):
    try:
        return proposal.get_adaptive_state()
    except Exception:
        return None


def proposal_from_checkpoint(checkpoint, chain=0):
    """Returns the adapted proposal of a chain in a checkpoint, to start a
    new run with it, e.g. with tinyDA.sample() and more chains, or with
    other posteriors. This is a warm start, not a continuation: use
    tinyDA.resume() to continue the run itself.

    The proposal keeps its adaptive state (see get_adaptive_state(): e.g.
    the scaling, the covariance, the adaptation counters, the sample
    moments of AdaptiveMetropolis and the archive of DREAM(Z) and
    KernelMALA), also when tinyDA.sample() sets it up for the new chains,
    and continues to adapt from there. For Delayed Acceptance and MLDA,
    this is the proposal of the coarsest level, which is what
    tinyDA.sample() takes.

    Parameters
    ----------
    checkpoint : str, os.PathLike or dict
        The checkpoint file, or a checkpoint loaded by load_checkpoint().
    chain : int, optional
        The index of the chain in the run. Default is 0.

    Returns
    -------
    tinyDA.Proposal
        A copy of the proposal, ready to be passed to tinyDA.sample().
    """

    from .proposal import _prepare_warm_start

    if not isinstance(checkpoint, dict):
        checkpoint = load_checkpoint(checkpoint)
    chains = checkpoint["chains"]
    if not 0 <= chain < len(chains):
        raise IndexError(
            "The checkpoint has {} chains, not chain {}.".format(len(chains), chain)
        )
    if chains[chain] is None:
        raise ValueError(
            "Chain {} had not been started, so its proposal has not "
            "adapted.".format(chain)
        )

    proposal = chains[chain].proposal
    while hasattr(proposal, "is_local"):  # MLDA levels
        proposal = proposal.proposal
    proposal = copy.deepcopy(proposal)

    # links to the old run, which the new run sets up again.
    if hasattr(proposal, "archive_reference"):
        proposal.archive_reference = None
    if hasattr(proposal, "posteriors") and hasattr(proposal, "kernel"):
        proposal.posteriors = None  # the remote posteriors of MultipleTry

    return _prepare_warm_start(proposal)


def checkpoint_to_result(checkpoint, trim=True):
    """Returns the samples in a checkpoint, in the format of the output of
    tinyDA.sample(), so that they can be used with
    tinyDA.to_inference_data().

    Parameters
    ----------
    checkpoint : str, os.PathLike or dict
        The checkpoint file, or a checkpoint loaded by load_checkpoint().
    trim : bool, optional
        If True (default), every chain is cut to the length of the shortest
        one on each level, as tinyDA.to_inference_data() needs chains of
        equal length. If False, each chain keeps its own length.

    Returns
    -------
    dict
        The output of tinyDA.sample() for the chains that were started
        (renumbered from 0; 'chain_indices' gives their index in the run),
        with the additional keys 'status' ('complete' if every chain has
        completed its iterations, 'incomplete' otherwise),
        'iterations_completed' (per chain in the run) and
        'iterations_target'.
    """

    from .sampler import _get_result_da, _get_result_mh, _get_result_mlda

    if not isinstance(checkpoint, dict):
        checkpoint = load_checkpoint(checkpoint)

    settings = checkpoint["settings"]
    all_chains = checkpoint["chains"]
    indices = [i for i, chain in enumerate(all_chains) if chain is not None]
    chains = [all_chains[i] for i in indices]
    completed = [iterations_completed(chain) for chain in all_chains]
    target = settings.get("iterations")

    if not chains:
        raise ValueError("No chain in the checkpoint has been started.")

    shortest = min(completed[i] for i in indices)
    sampler = checkpoint["sampler"]

    if sampler == "MH":
        result = _get_result_mh(chains, shortest)
    elif sampler == "DA":
        result = _get_result_da(
            chains, shortest, settings["subchain_length"], settings["store_coarse_chain"]
        )
    else:
        result = _get_result_mlda(
            chains,
            settings["levels"],
            shortest,
            settings["subchain_lengths"],
            settings["randomize_subchain_length"],
            settings["store_coarse_chain"],
        )

    # the failure records are keyed by the chain's index in the run.
    result["failed_evaluations"] = {
        i: records
        for i, records in zip(indices, result["failed_evaluations"].values())
    }

    # copy the lists, so that trimming them does not change the chains.
    for key, value in result.items():
        if isinstance(value, list):
            result[key] = list(value)

    if trim:
        _trim(result, len(chains))
    else:
        result["iterations"] = [completed[i] + 1 for i in indices]

    complete = len(chains) == len(all_chains) and (
        target is None or all(completed[i] >= target for i in indices)
    )
    result["status"] = "complete" if complete else "incomplete"
    result["iterations_completed"] = completed
    result["iterations_target"] = target
    result["chain_indices"] = indices
    result["seed"] = checkpoint.get("seed")

    return result


def _trim(result, n_chains):
    """Cuts every list of samples to the length of the shortest one of the
    same kind (level) across chains."""

    groups = {}
    for key, value in result.items():
        if not key.startswith(("chain_", "promoted_")) or not isinstance(value, list):
            continue
        prefix, _, index = key.rpartition("_")
        if index.isdigit() and int(index) < n_chains:
            groups.setdefault(prefix, []).append(key)

    for keys in groups.values():
        length = min(len(result[key]) for key in keys)
        for key in keys:
            del result[key][length:]
