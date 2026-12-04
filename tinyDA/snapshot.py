"""Snapshots of a chain at the start of an iteration, to roll an unfinished
iteration back.

If an iteration does not finish, because a model evaluation failed and
could not be rejected, or because the process was interrupted, the chain
is rolled back to the state it had at the start of that iteration: the
lists of links and acceptance flags, the state of the (adaptive) proposal,
the adaptive error model, the likelihood bias, the failure record and the
random number stream. The chain is then exactly as it was after its last
complete iteration, so it can be saved and continued as if the unfinished
iteration had never started.

A snapshot is taken every iteration, so it must be cheap. It is a shallow
copy of the attributes of the chain and of the stateful objects below it,
plus the length and the last element of each list. This relies on tinyDA
replacing arrays and objects when they change, rather than changing them
in place, which holds for all of tinyDA's proposals, error models and
likelihoods. Arrays that are changed in place must be listed in the class
attribute _snapshot_copy, so that they are copied.

Objects whose state is snapshotted, below the chain:
- objects whose class sets _snapshot_recurse = True (proposals, posteriors,
  tinyDA.RecursiveSampleMoments, the failure tracker), and
- likelihoods with a set_bias() method (adaptive error models).
"""

import numpy as np


def _is_stateful(value):
    if not hasattr(value, "__dict__") or isinstance(value, type):
        return False
    if getattr(type(value), "_snapshot_recurse", False):
        return True
    return callable(getattr(value, "set_bias", None))


def take_snapshot(obj, memo=None):
    """Returns a snapshot of obj and the stateful objects below it."""

    if memo is None:
        memo = {}
    if id(obj) in memo:
        return None
    memo[id(obj)] = True

    state = dict(obj.__dict__)

    # lists are kept as the same object, with their length and last element.
    lists = {
        name: (value, len(value), value[-1] if value else None)
        for name, value in state.items()
        if type(value) is list
    }

    # arrays that are changed in place are copied.
    copies = {
        name: state[name].copy()
        for name in getattr(obj, "_snapshot_copy", ())
        if isinstance(state.get(name), np.ndarray)
    }

    children = {}
    for name, value in state.items():
        if _is_stateful(value):
            child = take_snapshot(value, memo)
            if child is not None:
                children[name] = (value, child)

    return state, lists, copies, children


def restore_snapshot(obj, snapshot):
    """Restores obj, and the stateful objects below it, to a snapshot."""

    state, lists, copies, children = snapshot

    obj.__dict__.clear()
    obj.__dict__.update(state)
    obj.__dict__.update(copies)

    for name, (value, length, last) in lists.items():
        del value[length:]
        if length:
            value[length - 1] = last

    for name, (value, child) in children.items():
        restore_snapshot(value, child)


class Snapshot:
    """The state of a chain, and of the global numpy generator (the chain's
    own random number stream while it samples), at the start of an
    iteration."""

    def __init__(self, chain):
        self.chain = chain
        self.state = take_snapshot(chain)
        self.rng_state = np.random.get_state()

    def restore(self):
        restore_snapshot(self.chain, self.state)
        np.random.set_state(self.rng_state)
