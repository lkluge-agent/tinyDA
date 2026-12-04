"""Building and comparing chains, for the rollback and checkpoint tests."""

import numpy as np
from scipy.stats import multivariate_normal

from tinyDA.chain import Chain, DAChain, MLDAChain
from tinyDA.posterior import Posterior
from tinyDA.proposal import (
    GaussianRandomWalk,
    CrankNicolson,
    AdaptiveMetropolis,
    OperatorWeightedCrankNicolson,
    DREAMZ,
    MALA,
    KernelMALA,
)
from tinyDA.distributions import DefaultGaussianLogLike, AdaptiveGaussianLogLike

from failing_models import identity_model

DATA = np.array([0.2, -0.3])

# --------------------------------------------------------------------------------------------
# building chains


def scaled(factor):
    return lambda theta: factor * np.array(theta, dtype=float)


PROPOSALS = {
    "grw": lambda: GaussianRandomWalk(C=0.1 * np.eye(2), adaptive=True, period=5),
    "pcn": lambda: CrankNicolson(scaling=0.2, adaptive=True, period=5),
    "am": lambda: AdaptiveMetropolis(C0=0.1 * np.eye(2), t0=5, period=5, adaptive=True),
    "owpcn": lambda: OperatorWeightedCrankNicolson(
        B=0.5 * np.eye(2), scaling=0.5, adaptive=True, period=5
    ),
    "dreamz": lambda: DREAMZ(M0=10, adaptive=True, period=5),
    "mala": lambda: MALA(scaling=0.2, adaptive=True, period=5),
    "kmala": lambda: KernelMALA(M=30, t0=10, scaling=0.2, period=5),
}


def make_posteriors(models, adaptive_error_model=None):
    """One posterior per model, coarsest first."""
    prior = multivariate_normal(mean=np.zeros(2), cov=np.eye(2))
    n = len(models)
    likelihood = AdaptiveGaussianLogLike if adaptive_error_model else DefaultGaussianLogLike
    return [
        Posterior(prior, likelihood(DATA, 0.05 * (n - i) * np.eye(2)), model)
        for i, model in enumerate(models)
    ]


def build(kind, models, proposal="grw", rng_state=None, adaptive_error_model=None, **kwargs):
    """Builds a chain with fresh posteriors (one per model, coarsest first)
    and a fresh proposal."""

    posteriors = make_posteriors(models, adaptive_error_model)
    proposal = PROPOSALS[proposal]()
    options = dict(rng_state=rng_state, **kwargs)
    if kind == "MH":
        return Chain(posteriors[0], proposal, np.zeros(2), **options)
    if kind == "DA":
        return DAChain(
            posteriors[0],
            posteriors[1],
            proposal,
            options.pop("subchain_length", 3),
            options.pop("randomize_subchain_length", False),
            np.zeros(2),
            adaptive_error_model,
            options.pop("store_coarse_chain", True),
            **options,
        )
    return MLDAChain(
        posteriors,
        proposal,
        options.pop("subchain_lengths", [3, 2]),
        options.pop("randomize_subchain_length", False),
        np.zeros(2),
        adaptive_error_model,
        options.pop("store_coarse_chain", True),
        **options,
    )


def base_models(kind):
    return {"MH": [identity_model], "DA": [scaled(0.9), identity_model],
            "MLDA": [scaled(0.8), scaled(0.9), identity_model]}[kind]


# --------------------------------------------------------------------------------------------
# comparing chains


def levels(chain):
    """The list-holding objects of a chain, finest first."""
    if isinstance(chain, (Chain, DAChain)):
        return [chain]
    result = [chain]
    level = chain.proposal
    while hasattr(level, "is_local"):
        result.append(level)
        level = level.proposal
    return result


LIST_NAMES = [
    "chain", "accepted", "is_local", "promoted",
    "chain_coarse", "accepted_coarse", "is_coarse", "promoted_coarse",
    "subchain_lengths", "chain_fine", "accepted_fine",
]


def signature(chain):
    """Everything that defines the state of a chain, as comparable values."""
    sig = {}
    for depth, obj in enumerate(levels(chain)):
        for name in LIST_NAMES:
            value = getattr(obj, name, None)
            if value is None:
                continue
            if value and hasattr(value[0], "parameters"):
                sig[(depth, name)] = [
                    (np.asarray(link.parameters).tolist(), float(link.posterior))
                    for link in value
                ]
            else:
                sig[(depth, name)] = list(value)
    sig["proposal"] = _comparable(_coarsest_proposal(chain).get_adaptive_state())
    if hasattr(chain, "bias"):
        sig["bias"] = _comparable({"mu": chain.bias.get_mu(), "sigma": chain.bias.get_sigma()})
    sig["failures"] = [
        (f["iteration"], f["level"], np.asarray(f["parameters"]).tolist())
        for f in chain.failed_evaluations
    ]
    sig["consecutive_failures"] = chain.failures.consecutive_failures
    if chain._rng_state is not None:
        sig["rng"] = chain._rng_state[1].tolist() + [chain._rng_state[2]]
    return sig


def _coarsest_proposal(chain):
    proposal = chain.proposal
    while hasattr(proposal, "is_local"):
        proposal = proposal.proposal
    return proposal


def _comparable(value):
    if isinstance(value, dict):
        return {k: _comparable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "dataset"):  # gaussian_kde
        return value.dataset.tolist()
    return value


def assert_same_state(a, b):
    sig_a, sig_b = signature(a), signature(b)
    assert sig_a.keys() == sig_b.keys()
    for key in sig_a:
        assert sig_a[key] == sig_b[key], key


def assert_consistent(chain):
    if isinstance(chain, Chain):
        assert len(chain.chain) == len(chain.accepted)
    elif isinstance(chain, DAChain):
        n = len(chain.chain_fine)
        assert len(chain.accepted_fine) == len(chain.promoted_coarse) == n
        assert len(chain.subchain_lengths) == n - 1
        assert len(chain.accepted_coarse) == len(chain.is_coarse)
        assert len(chain.accepted_coarse) == 1 + (n - 1) * (chain.subchain_length + 1)
        if chain.store_coarse_chain:
            assert len(chain.chain_coarse) == len(chain.is_coarse)
    else:
        for depth, level in enumerate(levels(chain)):
            # without store_coarse_chain, coarser levels only keep their
            # latest links.
            if depth == 0 or chain.store_coarse_chain:
                assert len(level.chain) == len(level.accepted)
            if hasattr(level, "is_local"):
                assert len(level.is_local) == len(level.accepted)
        # all levels end at the same state.
        finest = chain.chain[-1].parameters
        for level in levels(chain)[1:]:
            assert level.chain[-1].parameters is finest


def iterations_done(chain):
    return len(chain.chain_fine if isinstance(chain, DAChain) else chain.chain) - 1
