"""Random number streams per chain.

All random draws in tinyDA (proposals, Metropolis-Hastings uniforms, random
subchain lengths, initial draws from the prior, ...) use the global legacy
numpy generator, np.random. To give each chain its own reproducible stream,
each chain keeps its own state of that generator, which is swapped in while
the chain is being built or sampled, and swapped out again afterwards.

The states are spawned from a numpy.random.SeedSequence, so the streams of
the chains are independent, and the stream of chain i only depends on the
seed and on i, not on the number of chains or on whether the chains run
sequentially or in parallel.
"""

import functools
import inspect
from contextlib import contextmanager

import numpy as np


def get_entropy(seed=None):
    """Returns the root entropy for the chain streams.

    Parameters
    ----------
    seed : int, list of int or None, optional
        The seed. If None (default), the entropy is drawn from the global
        numpy generator, so that calling np.random.seed() before sampling
        still makes a run reproducible.

    Returns
    ----------
    int or list of int
        The root entropy, which reproduces the same streams when it is
        passed as seed.
    """

    if seed is not None:
        return np.random.SeedSequence(seed).entropy

    entropy = np.random.randint(0, 2**32, size=4, dtype=np.uint64)
    return [int(e) for e in entropy]


def spawn_chain_states(seed, n_chains):
    """Returns one state of the global numpy generator per chain.

    Parameters
    ----------
    seed : int, list of int or None
        The seed, see get_entropy().
    n_chains : int
        The number of chains.

    Returns
    ----------
    tuple
        The root entropy (see get_entropy()) and a list of n_chains states,
        in the format of np.random.get_state().
    """

    entropy = get_entropy(seed)
    children = np.random.SeedSequence(entropy).spawn(n_chains)
    states = [
        np.random.RandomState(np.random.MT19937(child)).get_state()
        for child in children
    ]
    return entropy, states


@contextmanager
def chain_rng(chain):
    """Context manager that makes the global numpy generator use the
    stream of the given chain. On exit, the chain's state is updated and the
    previous global state is restored, also if an exception is raised.

    If the chain has no stream of its own (its _rng_state is None), the
    global generator is used directly, as before.
    """

    own_state = getattr(chain, "_rng_state", None)
    if own_state is None:
        yield
        return

    global_state = np.random.get_state()
    np.random.set_state(own_state)
    try:
        yield
    finally:
        chain._rng_state = np.random.get_state()
        np.random.set_state(global_state)


def sync_chain_rng(chain):
    """While a chain samples, its stream is in the global generator, and its
    _rng_state is out of date. This brings _rng_state up to date, e.g.
    before the chain is saved. Call it only inside chain_rng(chain)."""

    if getattr(chain, "_rng_state", None) is not None:
        chain._rng_state = np.random.get_state()


def with_chain_rng(method):
    """Decorator for chain methods that draw random numbers, so that they
    use the chain's own stream (see chain_rng())."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with chain_rng(self):
            return method(self, *args, **kwargs)

    return wrapper


def init_with_chain_rng(init):
    """Decorator for chain constructors. It takes the keyword argument
    rng_state (a state in the format of np.random.get_state(), or None),
    stores it as the chain's stream, and builds the chain with it."""

    @functools.wraps(init)
    def wrapper(self, *args, rng_state=None, **kwargs):
        self._rng_state = rng_state
        with chain_rng(self):
            init(self, *args, **kwargs)

    # show rng_state in the signature, which Ray uses to check the
    # arguments of remote actors.
    signature = inspect.signature(init)
    parameters = list(signature.parameters.values())
    parameters.append(
        inspect.Parameter("rng_state", inspect.Parameter.KEYWORD_ONLY, default=None)
    )
    wrapper.__signature__ = signature.replace(parameters=parameters)

    # Ray unwraps methods (inspect.unwrap) before reading their signature,
    # which would hide rng_state again.
    del wrapper.__wrapped__

    return wrapper


# --------------------------------------------------------------------------------------------
# scipy distributions and the global generator after pickling and copying
#
# scipy.stats distributions draw from the global numpy generator unless
# they were given their own random_state. When such a distribution is
# pickled (e.g. to send it to a Ray actor) or deep-copied, the copy draws
# from a frozen copy of the global generator instead, which ignores the
# chain's stream, and gives the same numbers in every copy. Posterior and
# Proposal therefore record which of their distributions use the global
# generator, and point the copies back to it.

_MAX_DEPTH = 4


def _global_generator():
    return np.random.mtrand._rand


def _is_scipy_stats(obj):
    return type(obj).__module__.startswith("scipy.stats")


def _is_tinyda_distribution(obj):
    return type(obj).__module__ == "tinyDA.distributions"


def _is_walkable(obj):
    return (
        _is_scipy_stats(obj)
        or _is_tinyda_distribution(obj)
        or isinstance(obj, (list, tuple, dict))
    )


def _children(obj, top_level):
    if isinstance(obj, dict):
        return list(obj.items())
    if isinstance(obj, (list, tuple)):
        # only look into lists of distributions, not e.g. lists of links.
        if not obj or not _is_walkable(obj[0]):
            return []
        return list(enumerate(obj))
    if top_level or _is_tinyda_distribution(obj):
        return list(getattr(obj, "__dict__", {}).items())
    return []


def global_rng_paths(obj, top_level=True, path=(), depth=0):
    """Returns the paths (tuples of attribute names, keys and indices) from
    obj to the scipy.stats distributions below it that draw from the global
    numpy generator. obj itself, containers and tinyDA distributions (e.g.
    JointPrior) are searched."""

    if depth > _MAX_DEPTH:
        return []

    if _is_scipy_stats(obj):
        try:
            random_state = obj.random_state
        except Exception:
            return []
        return [path] if random_state is _global_generator() else []

    paths = []
    for key, child in _children(obj, top_level):
        if _is_walkable(child):
            paths += global_rng_paths(child, False, path + (key,), depth + 1)
    return paths


def _resolve(obj, path):
    for key in path:
        if isinstance(obj, (dict, list, tuple)):
            obj = obj[key]
        else:
            obj = getattr(obj, key)
    return obj


def use_global_rng(obj, paths):
    """Makes the distributions at the given paths below obj draw from the
    global numpy generator again."""

    for path in paths:
        try:
            _resolve(obj, path).random_state = _global_generator()
        except (AttributeError, KeyError, IndexError, TypeError):
            pass


class GlobalRNGState:
    """Mixin for pickling and copying: distributions that drew from the
    global numpy generator still do so in the copy."""

    _global_rng_key = "_tinyDA_global_rng_paths"

    def __getstate__(self):
        state = self.__dict__.copy()
        state[self._global_rng_key] = global_rng_paths(self)
        return state

    def __setstate__(self, state):
        paths = state.pop(self._global_rng_key, [])
        self.__dict__.update(state)
        use_global_rng(self, paths)
