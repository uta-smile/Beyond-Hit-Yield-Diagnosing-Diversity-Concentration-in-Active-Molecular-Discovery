"""One-step lookahead planning for hit discovery.

A myopic policy scores a batch by what it yields now. This scores a batch by
what it yields now *plus* what the following round would yield once this batch's
results are known:

    V(S) = E_fantasy[ immediate(S) + gamma * next_round(D union (S, y_S)) ]

The expectation is over **joint** posterior draws for S. Joint matters: five
analogues do not get independent outcomes, and a campaign simulated under
independent draws explores a world where neighbouring compounds are unrelated,
which is the structure that makes lead optimization work in the first place.

Two safeguards, both from the project plan and both easy to get wrong:

* **Fantasy outcomes never enter the real history.** They condition a temporary
  belief used for scoring and are discarded. Only assay results are recorded.
* **The hit threshold the planner optimises is estimated from revealed labels
  only.** Using the evaluation threshold, which is a quantile of the full
  dataset including unseen pool labels, would leak the answer into the policy.

Candidate batches come from a proposal set rather than enumeration: all
C(|pool|, 5) batches is astronomically large, so the planner scores a shortlist
built from the myopic batch, the UCB batch, and Thompson draws, which covers
both the exploitative and the plausibly-optimal corners of the space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from trustmol.models.surrogate import TanimotoGP


@dataclass
class LookaheadConfig:
    n_candidate_batches: int = 20
    n_fantasies: int = 8
    gamma: float = 1.0
    #: Rounds simulated after the batch being scored. h=1 credits only the very
    #: next round, which structurally undervalues a probe whose payoff arrives
    #: later -- the main untested caveat on every planning result here.
    #:
    #: Deeper horizons use *rollout* rather than tree search: exact h=2 would
    #: need candidate_batches x fantasies squared conditionings per round, tens
    #: of thousands, while rolling a greedy policy forward costs one extra
    #: conditioning per step. Only the first step's outcomes are sampled; later
    #: steps take the posterior mean, because sampling at every depth
    #: reintroduces the estimate noise that an argmax over batches turns into
    #: bias, which has already caused two defects in this planner.
    horizon: int = 1
    #: Clamp the horizon to the rounds that remain, so the planner never values
    #: a future it cannot buy.
    #:
    #: Without this the value function is stationary in remaining budget: the
    #: same coverage/hit balance applies in round 1 and round 20, and on the
    #: last round the planner still credits a probe for what the *next* round
    #: would do with it. There is no next round. The effect is worst for
    #: ``objective="set"``, which can spend its final picks opening families it
    #: has no budget left to exploit.
    #:
    #: This matters for the comparison as much as for the policy. DAS -- the
    #: prior art this project measures itself against -- derives its whole
    #: explore-then-exploit schedule from ``remain_budget``: large per-class
    #: sums early make it explore, a draining budget makes it exploit, and
    #: freezing that schedule at one arbitrary point is what made our capped
    #: reimplementation lose to its own one-step comparator (71d80a6).
    #: ``campaign.py`` passes DAS its remaining budget and passed the planner
    #: nothing, so the baseline had the mechanism and the method under test did
    #: not.
    #:
    #: This is the cheap half of budget-awareness -- the adaptive horizon the
    #: project plan lists as unimplemented. It does not schedule the
    #: coverage/hit *weight*, which is the other half and is not built.
    adaptive_horizon: bool = True
    #: Model class used for the *rollout*, i.e. for conditioning on imagined outcomes.
    #:
    #: None means "whatever the outer model is", via ``type(model)``. That is the right
    #: default and it used to be impossible: both rollout constructions hardcoded
    #: ``TanimotoGP``, so replacing the outer surrogate produced a planner that scored
    #: with one model and simulated with another. It ran, returned plausible numbers,
    #: and measured neither model.
    #:
    #: Set it deliberately to study that hybrid. The planner's inner model decides the
    #: quality of the simulated futures, so "plan with A, score with B" is a real design
    #: choice rather than a bug -- it just has to be chosen rather than inherited. This
    #: matters here because the planner needs the whole predictive distribution, not the
    #: ranking, and this project's posterior has tails about 7x too thin (2.3% of
    #: outcomes beyond 3 sigma against 0.3% expected).
    inner_model: type | None = None
    #: What the planner plans *for*.
    #:
    #: "hits" maximises expected hits, which is what every earlier experiment
    #: used. "set" puts the set-level utility inside the value function, so the
    #: planner asks which batch leads to the best future *family coverage*
    #: rather than the most compounds above threshold.
    #:
    #: These are different combinations of A and B. Running a hit-maximising
    #: planner alongside a coverage-reserving heuristic puts the two mechanisms
    #: on separate picks and lets them compete for budget; composing them makes
    #: the planner's own objective set-level, which is what the project plan
    #: specified and what "plan ahead for diversity" means.
    objective: str = "hits"
    #: Shape of the per-family reward in the composed objective: "indicator",
    #: "sqrt" or "log". The indicator is the limiting corner of the concave
    #: family and the most aggressive diversity weighting possible; "log" is
    #: what DAS optimises. Everything this project measured about composition
    #: used the corner, so the interior was never tested.
    set_utility: str = "indicator"
    #: Weight on potency in the composed objective, as alpha in
    #: U(S,f) = alpha*max f(x) + beta*(families covered).
    alpha: float = 0.0
    #: Draws used for the composed objective's immediate term.
    #:
    #: The set value is not additive, so unlike expected hits it has no closed
    #: form and must be sampled. Sampling it with ``n_fantasies`` draws is what
    #: made the composed cell collapse: a five-compound batch contains no hit
    #: in 59% of draws at a 10% hit rate and 89% at 2.4%, so with eight draws
    #: the term is zero for most batches and quantised to eighths for the rest.
    #: The planner then ranks batches on the rollout alone and throws away
    #: immediate hit probability, which is most of the signal.
    #:
    #: This term only needs draws of the batch's own values -- a 5x5 Cholesky --
    #: so it can take far more samples than the rollout, which pays a full
    #: conditioning per draw. Same fix in spirit as ``analytic_immediate``:
    #: an argmax over candidate batches punishes a noisy estimate, so spend
    #: samples where they are cheap.
    n_set_samples: int = 256
    #: Candidates considered per round; the joint posterior work is cubic in it.
    candidate_cap: int = 600
    #: Pool subsample used to value the *next* round, for cost only.
    next_round_cap: int = 600
    ucb_beta: float = 2.0
    #: Score the immediate term analytically as sum P(y >= tau) instead of
    #: counting hits in sampled fantasies. Both are unbiased for a *single*
    #: batch, but the planner takes an argmax over ~20 candidate batches, and
    #: an argmax over noisy estimates is biased upward for whichever batch got
    #: lucky draws -- the optimizer's curse. High-variance batches have noisier
    #: estimates, so sampling systematically favours over-exploration.
    #: Default true: this is a correctness fix, not a tuning knob. Sampling the
    #: immediate term cost ~7 hits on the datasets where the planner lost worst.
    #: Common random numbers across candidate batches would cut the residual
    #: noise in the next-round term too, but that needs the sampler to accept
    #: pre-drawn normals and is not implemented.
    analytic_immediate: bool = True


def _p_hit(mu: np.ndarray, var: np.ndarray, tau: float) -> np.ndarray:
    """P(y >= tau) under the posterior. The objective is hit count, so the
    planner optimises probability of exceeding threshold, not predicted potency."""
    sd = np.sqrt(np.maximum(var, 1e-12))
    return norm.sf((tau - mu) / sd)


def propose_batches(
    model: TanimotoGP,
    K_rt,
    ds_K,
    remaining: np.ndarray,
    batch: int,
    cfg: LookaheadConfig,
    tau: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Shortlist of candidate batches, as local indices into ``remaining``.

    The exploitative proposals are taken over the *whole* remaining pool. That
    is the point of including them, and it was quietly broken: they used to be
    drawn from the same ``candidate_cap`` subsample as the Thompson draws, so
    on 26 of 30 MoleculeACE sets -- where the planner saw a median 53% of what
    greedy scores -- the myopic batch in the shortlist was not the myopic
    batch. A planner that cannot propose greedy's own choice can lose to greedy
    by never having seen it, which is a property of the shortlist rather than
    of planning.

    Only the Thompson proposals still need a subsample, because they draw from
    the joint posterior and that is cubic in the candidate count.
    """
    mu, var = model.predict_k(K_rt)
    p = _p_hit(mu, var, tau)
    out: list[np.ndarray] = [np.argsort(-p)[:batch]]  # myopic on P(hit)
    out.append(np.argsort(-(mu + cfg.ucb_beta * np.sqrt(var)))[:batch])

    n_ts = max(0, cfg.n_candidate_batches - len(out))
    m = len(remaining)
    if n_ts:
        sub = (np.arange(m) if m <= cfg.candidate_cap
               else rng.choice(m, size=cfg.candidate_cap, replace=False))
        g = remaining[sub]
        draws = model.posterior_samples_k(K_rt[sub], ds_K[np.ix_(g, g)], n_ts, rng)
        for d in range(n_ts):
            out.append(sub[np.argsort(-draws[d])[:batch]])

    # Deduplicate batches that came out identical.
    seen, uniq = set(), []
    for b in out:
        key = tuple(sorted(int(i) for i in b))
        if key not in seen:
            seen.add(key)
            uniq.append(np.asarray(b, dtype=int))
    return uniq


def _phi(x: np.ndarray, kind: str) -> np.ndarray:
    """Per-family reward as a function of hits already found in that family.

    Any positive, increasing, concave function encodes diminishing returns and
    therefore rewards diversity; which one sets how fast the returns diminish.

    * ``indicator`` is the limiting member: the first hit in a family is worth
      everything and the second is worth nothing. This is the utility the
      project proposed, and it is the most aggressive diversity weighting that
      exists -- a planner using it stops mining a series the moment it opens
      one, however rich that series turns out to be.
    * ``sqrt`` and ``log`` are the interior. ``log`` is what DAS optimises.
      They still discount a well-worked family but keep harvesting it.
    """
    if kind == "indicator":
        return np.minimum(x, 1.0)
    if kind == "sqrt":
        return np.sqrt(x)
    if kind == "log":
        return np.log1p(x)
    raise ValueError(kind)


def _set_value(
    draw: np.ndarray,
    fam_idx: np.ndarray,
    tau: float,
    counts: np.ndarray,
    kind: str,
    alpha: float,
) -> float:
    """Set-level utility of a batch under one sampled landscape.

        U(S, f) = sum_g [ phi(m_g + n_g(S)) - phi(m_g) ]

    where ``m_g`` is the hits already found in family g and ``n_g(S)`` the
    batch's hits in it. Non-additive by construction: with a concave phi the
    batch's value depends on how its hits are distributed over families, not
    only on how many there are. With ``indicator`` this is exactly the count of
    newly opened families, which is what this function used to compute.
    """
    hit = draw >= tau
    if not hit.any():
        return alpha * float(draw.max()) if alpha else 0.0
    g = fam_idx[hit]
    touched, n_g = np.unique(g, return_counts=True)
    base = counts[touched]
    val = float((_phi(base + n_g, kind) - _phi(base, kind)).sum())
    if alpha:
        val += alpha * float(draw[hit].max())
    return val


def score_batch(
    ds_K,
    y_train,
    train_idx: np.ndarray,
    cand_global: np.ndarray,
    batch_local: np.ndarray,
    next_global: np.ndarray,
    model: TanimotoGP,
    K_ct,
    K_cc,
    tau: float,
    cfg: LookaheadConfig,
    rng: np.random.Generator,
    batch: int,
    families: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    rounds_left: int | None = None,
) -> float:
    """Expected hits from this batch plus the round that follows it."""
    sel_global = cand_global[batch_local]

    # Rounds this batch can actually be followed by. `rounds_left` counts the
    # current round, so the batch under consideration consumes one of them.
    # On the final round this is 0 and the planner is exactly myopic, which is
    # the correct value function rather than a special case.
    h_eff = max(1, cfg.horizon)
    if cfg.adaptive_horizon and rounds_left is not None:
        h_eff = min(h_eff, max(0, rounds_left - 1))

    # Joint fantasy outcomes for the batch, from the current belief.
    sub_ct = K_ct[batch_local]
    sub_cc = K_cc[np.ix_(batch_local, batch_local)]
    fantasies = model.posterior_samples_k(sub_ct, sub_cc, cfg.n_fantasies, rng)

    aug_idx = np.concatenate([train_idx, sel_global])
    K_aug = ds_K[np.ix_(aug_idx, aug_idx)]
    # The next round may not re-buy what this batch already took.
    nxt = np.setdiff1d(next_global, sel_global, assume_unique=False)
    # No rollout to run -- either the horizon is clamped to zero on the final
    # round, or nothing is left to value it with. Score the immediate term and
    # return it. This used to `return 0.0`, which gave every candidate batch the
    # same score and made the choice arbitrary exactly when the batch's own
    # value is the only thing that matters.
    if h_eff == 0 or len(nxt) == 0:
        h_eff = 0
        nxt = np.empty(0, dtype=int)

    set_mode = cfg.objective == "set" and families is not None
    fam_batch = families[sel_global] if set_mode else None
    cov = counts if counts is not None else np.zeros(1)

    if cfg.analytic_immediate and not set_mode:
        mu_b, var_b = model.predict_k(sub_ct)
        immediate_analytic = float(_p_hit(mu_b, var_b, tau).sum())
    elif set_mode and cfg.analytic_immediate:
        # Still sampled, because the set value is not additive, but over many
        # more draws than the rollout can afford. These are joint draws of the
        # batch alone, so dependence between its members is preserved -- which
        # matters here, since two analogues landing above threshold together is
        # exactly the event that earns no second family.
        big = model.posterior_samples_k(sub_ct, sub_cc, cfg.n_set_samples, rng)
        immediate_analytic = float(np.mean([
            _set_value(big[i], fam_batch, tau, cov, cfg.set_utility, cfg.alpha)
            for i in range(big.shape[0])
        ]))

    total = 0.0
    for f in range(cfg.n_fantasies):
        y_aug = np.concatenate([y_train, fantasies[f]])
        if set_mode:
            # Scored by how many *new* families the batch opens, so a second
            # compound in a covered family adds nothing. That non-additivity is
            # the point: it makes a batch's value depend on its composition.
            immediate = (immediate_analytic if cfg.analytic_immediate
                         else _set_value(fantasies[f], fam_batch, tau, cov,
                                         cfg.set_utility, cfg.alpha))
        elif cfg.analytic_immediate:
            immediate = immediate_analytic
        else:
            immediate = float((fantasies[f] >= tau).sum())

        tmp = (cfg.inner_model or type(model))(
            log_signal=model.log_signal, log_noise=model.log_noise)
        # Pin the standardisation to the model that generated these fantasies,
        # so every candidate batch is scored on one common scale.
        tmp.fit_k(
            K_aug, y_aug, optimize=False,
            y_mean=model._y_mean, y_std=model._y_std,
        )

        # Roll a greedy policy forward `horizon` rounds, conditioning on each
        # round's imagined outcomes so that a probe is credited for what it
        # changes later, not only for what it returns next.
        future = 0.0
        cur_idx, cur_y = aug_idx, y_aug
        avail = nxt
        for step in range(h_eff):
            if len(avail) == 0:
                break
            K_av = ds_K[np.ix_(avail, cur_idx)]
            mu_n, var_n = tmp.predict_k(K_av)
            p_next = _p_hit(mu_n, var_n, tau)
            take = min(batch, len(avail))

            if set_mode:
                # Value the next round by the *set utility* it could add, given
                # what this batch's fantasy already covered.
                #
                # What the old branch actually got wrong, stated narrowly: it
                # took one compound from each uncovered family in descending p
                # and summed their P(hit), which *is* the expected number of
                # newly opened families, the same unit as the immediate term --
                # so most of this term was already right. The defect was the
                # remainder-fill loop: when fewer than `take` uncovered
                # families appeared among the candidates, it appended top-p
                # compounds regardless of family and credited their full P(hit)
                # to a family-denominated sum. How often that fired was never
                # logged, so the defect's size is unknown and no result in this
                # project is attributed to it. Rare on ~110-family MoleculeACE
                # pools; plausibly common on few-series RetroDMTA targets late
                # in a campaign.
                #
                # Greedy on expected marginal utility, p * [phi(m+1) - phi(m)],
                # with m updated as picks are made. Under `indicator` this
                # reduces to taking one compound from each uncovered family,
                # which is what the old branch did by hand.
                cnt = cov.astype(float).copy()
                np.add.at(cnt, fam_batch[fantasies[f] >= tau], 1.0)
                fam_av = families[avail]
                picked_local = []
                remaining_mask = np.ones(len(avail), dtype=bool)
                gain = 0.0
                for _ in range(take):
                    d_phi = (_phi(cnt[fam_av] + 1.0, cfg.set_utility)
                             - _phi(cnt[fam_av], cfg.set_utility))
                    val = np.where(remaining_mask, p_next * d_phi, -np.inf)
                    j = int(np.argmax(val))
                    if not np.isfinite(val[j]):
                        break
                    gain += float(val[j])
                    cnt[fam_av[j]] += 1.0
                    remaining_mask[j] = False
                    picked_local.append(j)
                pick_local = np.asarray(picked_local, dtype=int)
                future += (cfg.gamma**step) * gain
            else:
                pick_local = np.argsort(-p_next)[:take]
                future += (cfg.gamma**step) * float(p_next[pick_local].sum())

            if step + 1 >= h_eff:
                break
            # Advance the simulated campaign: the posterior mean stands in for
            # the outcome, so deeper steps gain information through variance
            # reduction without adding sampling noise.
            picked = avail[pick_local]
            cur_idx = np.concatenate([cur_idx, picked])
            cur_y = np.concatenate([cur_y, mu_n[pick_local]])
            avail = np.setdiff1d(avail, picked)
            tmp = (cfg.inner_model or type(model))(
                log_signal=model.log_signal, log_noise=model.log_noise)
            tmp.fit_k(
                ds_K[np.ix_(cur_idx, cur_idx)], cur_y, optimize=False,
                y_mean=model._y_mean, y_std=model._y_std,
            )

        total += immediate + cfg.gamma * future
    return total / cfg.n_fantasies


def select(
    ds_K,
    y: np.ndarray,
    train_idx: np.ndarray,
    remaining: np.ndarray,
    batch: int,
    tau: float,
    model: TanimotoGP,
    cfg: LookaheadConfig,
    rng: np.random.Generator,
    families: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    rounds_left: int | None = None,
) -> np.ndarray:
    """Return the chosen batch as global indices."""
    m = len(remaining)
    K_rt = ds_K[np.ix_(remaining, train_idx)]

    nxt = (
        remaining[rng.choice(m, size=cfg.next_round_cap, replace=False)]
        if m > cfg.next_round_cap
        else remaining
    )

    batches = propose_batches(model, K_rt, ds_K, remaining, batch, cfg, tau, rng)

    # Scoring only ever touches the proposed members, so the candidate set is
    # their union -- at most n_candidate_batches * batch points. The joint
    # covariance is over that handful rather than over the whole pool, which is
    # what keeps the full-pool shortlist affordable.
    cand_local = np.unique(np.concatenate(batches))
    cand = remaining[cand_local]
    pos = {int(v): i for i, v in enumerate(cand_local)}
    K_ct = ds_K[np.ix_(cand, train_idx)]
    K_cc = ds_K[np.ix_(cand, cand)]

    best, best_v = batches[0], -np.inf
    for b in batches:
        b_local = np.array([pos[int(i)] for i in b], dtype=int)
        v = score_batch(
            ds_K, y[train_idx], train_idx, cand, b_local, nxt,
            model, K_ct, K_cc, tau, cfg, rng, batch,
            families=families, counts=counts, rounds_left=rounds_left,
        )
        if v > best_v:
            best, best_v = b_local, v
    return cand[best]
