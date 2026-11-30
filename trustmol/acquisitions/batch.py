"""Diversity-aware batch acquisition baselines.

Phase 1 showed that standard pointwise policies leave 92% of achievable
chemical-family coverage unclaimed, and that greedy selection is *worse than
random* at it. That gap is the case for a set-level objective — but only if
methods built for exactly this problem do not already close it.

These are those methods. They are implemented to be strong, not to lose:

* **DPP** uses the quality-weighted determinantal point process from the
  diversified-batch-BO line of work, restricted to a relevance set of plausible
  maximizers so that diversity is spent among good compounds rather than across
  the whole library. Batch selection is greedy log-determinant maximisation
  (the MAP batch), which in practice beats sampling from the DPP, so this is
  the stronger variant rather than the literal sampling algorithm.
* **qPO** selects the batch most likely to *contain* the pool optimum, from
  joint posterior samples. It diversifies only where the posterior genuinely
  disagrees about where the optimum lies, which is the principle the set-level
  objective generalises — making it the most direct competitor.

Both reason over the joint posterior, so both are capped to a candidate subset
per round for tractability; the cap is a documented approximation.
"""

from __future__ import annotations

import numpy as np


def _greedy_logdet(sim: np.ndarray, quality: np.ndarray, batch: int) -> np.ndarray:
    """Greedy MAP of the L-ensemble ``diag(q) S diag(q)``.

    Each step adds the candidate with the largest conditional variance given
    those already chosen, which is the standard incremental-Cholesky form of
    greedy log-determinant maximisation.
    """
    L = sim * np.outer(quality, quality)
    m = len(quality)
    batch = min(batch, m)
    d2 = np.clip(np.diag(L).copy(), 1e-12, None)
    cis = np.zeros((batch, m))
    chosen: list[int] = []
    for it in range(batch):
        j = int(np.argmax(d2))
        chosen.append(j)
        if it + 1 == batch:
            break
        ci = cis[:it, j]
        e = (L[j] - cis[:it].T @ ci) / np.sqrt(d2[j])
        cis[it] = e
        d2 = np.clip(d2 - e**2, 1e-12, None)
        d2[chosen] = -np.inf
    return np.array(chosen, dtype=int)


def _quality(ucb_rel: np.ndarray, alpha: float) -> np.ndarray:
    z = (ucb_rel - ucb_rel.max()) / (ucb_rel.std() + 1e-9)
    return np.exp(alpha * z)  # bounded above by 1; no overflow


def dpp_structural(
    mu: np.ndarray,
    sd: np.ndarray,
    similarity_fn,
    batch: int,
    relevance_size: int = 200,
    beta: float = 2.0,
    alpha: float = 1.0,
) -> np.ndarray:
    """DPP batch whose diversity kernel is *structural* similarity.

    The strongest available competitor to a set-level objective on a
    chemical-family metric, and the honest test of it. The posterior-covariance
    DPP diversifies in the space the model is uncertain about; this one
    diversifies in the space the metric is actually defined on. If structural
    diversity alone closes the family-coverage gap, then that gap is not
    evidence for reward-uncertainty-aware set optimization — it is evidence
    that someone forgot to diversify structurally.

    ``similarity_fn`` maps relevance-set indices to their pairwise similarity,
    so only a 200x200 block is ever materialised.
    """
    ucb = mu + beta * sd
    rel = np.argsort(-ucb)[: min(relevance_size, len(mu))]
    sim = similarity_fn(rel)
    return rel[_greedy_logdet(sim, _quality(ucb[rel], alpha), batch)]


def dpp_greedy(
    mu: np.ndarray,
    cov: np.ndarray,
    batch: int,
    relevance_size: int = 200,
    beta: float = 2.0,
    alpha: float = 1.0,
) -> np.ndarray:
    """Quality-weighted DPP MAP batch. Returns indices into the candidate array.

    The L-ensemble is ``L = diag(q) C diag(q)`` with ``C`` the posterior
    *correlation* matrix and ``q`` a quality term increasing in the UCB score.
    ``log det`` of a submatrix then rewards batches that are both high quality
    and mutually uninformative.

    Selection uses the standard incremental Cholesky greedy: each step adds the
    candidate with the largest conditional variance after accounting for those
    already chosen.
    """
    n = len(mu)
    batch = min(batch, n)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))

    # Relevance set: diversity is only useful among plausible maximizers.
    ucb = mu + beta * sd
    rel = np.argsort(-ucb)[: min(relevance_size, n)]

    c = cov[np.ix_(rel, rel)]
    s = np.sqrt(np.clip(np.diag(c), 1e-12, None))
    corr = c / np.outer(s, s)
    return rel[_greedy_logdet(corr, _quality(ucb[rel], alpha), batch)]


def qpo(draws: np.ndarray, batch: int) -> np.ndarray:
    """Probability-of-optimality batch: maximise P(batch contains the optimum).

    Each posterior sample is one plausible activity landscape and votes for its
    own best compound. Choosing the batch that covers the most distinct votes is
    a maximum-coverage problem; greedy is the standard (1 - 1/e) approximation
    and is what makes this diversify *only* where the posterior is genuinely
    unsure which compound is best.

    ``draws`` is (n_samples, n_candidates). Returns indices into the candidates.
    """
    winners = np.argmax(draws, axis=1)
    n_samples = len(winners)
    uncovered = np.ones(n_samples, dtype=bool)
    chosen: list[int] = []
    for _ in range(batch):
        votes = np.bincount(winners[uncovered], minlength=draws.shape[1])
        j = int(np.argmax(votes))
        if votes[j] == 0:
            # Posterior agrees on the optimum; spend the rest of the batch on
            # the highest expected value among compounds not already taken.
            mean = draws.mean(axis=0)
            mean[chosen] = -np.inf
            j = int(np.argmax(mean))
        chosen.append(j)
        uncovered &= winners != j
    return np.array(chosen, dtype=int)
