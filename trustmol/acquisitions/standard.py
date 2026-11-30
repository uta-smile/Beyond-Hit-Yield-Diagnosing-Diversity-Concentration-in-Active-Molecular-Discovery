"""Phase 1 acquisition policies.

All take the same surrogate and candidate pool and return the indices of one
batch. Keeping them behind one signature is what makes the comparison a
comparison: nothing differs between them except the decision rule.

``oracle`` is not a method. It is the upper bound — what a policy that already
knows every label would achieve — and it is here because the headroom between
the best real policy and the oracle is what determines whether more elaborate
machinery has anywhere to go.
"""

from __future__ import annotations

import numpy as np

# Candidate subsample for Thompson sampling. Joint posterior sampling needs a
# Cholesky over the candidate set, which is cubic; capping keeps the sweep
# tractable. Documented because it is an approximation, not a design choice.
TS_CANDIDATE_CAP = 1200


def random_policy(rng, pool_idx, batch, **_):
    return rng.choice(pool_idx, size=min(batch, len(pool_idx)), replace=False)


def greedy(mu, pool_idx, batch, **_):
    """Highest posterior mean. Tests whether exploration is worth anything."""
    order = np.argsort(-mu)
    return pool_idx[order[:batch]]


def ucb(mu, var, pool_idx, batch, beta: float = 2.0, **_):
    score = mu + beta * np.sqrt(var)
    order = np.argsort(-score)
    return pool_idx[order[:batch]]


def thompson_from_draws(draws: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Batch Thompson selection given joint landscape draws.

    ``draws`` is (batch, n_candidates): one coherent plausible activity landscape
    per batch slot, each slot taking that landscape's best unclaimed compound.
    Diversity here is a consequence of posterior uncertainty rather than an
    explicit diversity term — the behaviour ROSA generalises.
    """
    batch = draws.shape[0]
    chosen: list[int] = []
    for s in range(batch):
        for j in np.argsort(-draws[s]):
            if int(j) not in chosen:
                chosen.append(int(j))
                break
    return candidates[np.array(chosen, dtype=int)]


def oracle(y_pool, pool_idx, batch, **_):
    """Upper bound: the batch a policy with full knowledge would pick."""
    order = np.argsort(-y_pool)
    return pool_idx[order[:batch]]


def oracle_hits(y_pool, pool_idx, batch, tau, **_):
    """Upper bound for the hit-discovery metric specifically.

    Picking the strongest compounds and picking the most *hits* coincide when
    hits are defined by a potency threshold, but keeping this separate makes the
    bound explicit for the metric actually being reported.
    """
    hit_mask = y_pool >= tau
    hidx = np.flatnonzero(hit_mask)
    if len(hidx) >= batch:
        best = hidx[np.argsort(-y_pool[hidx])][:batch]
    else:
        rest = np.argsort(-y_pool)
        best = np.concatenate([hidx, [i for i in rest if i not in set(hidx)][: batch - len(hidx)]])
    return pool_idx[np.asarray(best, dtype=int)]


POLICIES = ("random", "greedy", "ucb", "thompson", "oracle")
