"""Retrospective budget-constrained campaign loop.

One campaign is: start from a seed of already-measured compounds, then spend an
assay budget in batches, refitting the surrogate on what has actually been
revealed. A policy may only ever use labels it paid for.

Safeguards enforced here, because they are the ones that quietly invalidate
retrospective benchmarks:

* The surrogate sees revealed labels only. Nothing from the unlabelled pool
  enters the fit.
* The hit threshold is a property of the dataset fixed before the campaign
  starts, never recomputed from what a policy has found, so policies cannot
  move their own goalposts.
* Every policy on a given (dataset, seed) gets the *identical* seed split and
  candidate pool. Comparisons are paired; differences are not split luck.
* Censored compounds can be dropped from the surrogate's training signal
  without being removed from the pool, so a policy may still waste budget on
  them exactly as a real project would.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import norm as _norm

from trustmol.acquisitions import batch as bacq
from trustmol.acquisitions import standard as acq
from trustmol.models.surrogate import TanimotoGP
from trustmol.planning import lookahead as la


@dataclass
class CampaignSpec:
    #: Absolute number of already-measured compounds a campaign starts from.
    #: Fixed rather than a fraction so that a 400-compound project and a
    #: 3600-compound one pose the same decision problem, and because a realistic
    #: lead-optimization campaign starts from a hundred-odd measured compounds
    #: regardless of how large the eventual series grows.
    seed_size: int = 100
    budget: int = 100
    batch_size: int = 5
    hit_quantile: float = 0.90
    refit_every: int = 4
    temporal_seed: bool = False
    ucb_beta: float = 2.0
    #: Candidate subset for policies that need the joint posterior. Their cost is
    #: cubic in candidate count, so the pool is subsampled each round. Documented
    #: as an approximation, not a design choice.
    ts_candidate_cap: int = 1000
    #: Posterior landscape samples for probability-of-optimality estimates.
    posterior_samples: int = 64
    dpp_relevance_size: int = 200
    #: Quality weight in the DPP L-ensemble. Low values approach pure structural
    #: diversity, high values approach greedy. Never swept until the tuning
    #: parity run, which is a fairness gap the sweep exists to close.
    dpp_alpha: float = 1.0
    #: Series the campaign is required to cover, for constrained policies.
    k_series: int = 2
    #: Tie width for `greedy_tied`. A compound is "tied" with the best available
    #: candidate when its hit probability is within this fraction of the maximum,
    #: which bounds the expected yield given up at budget * tied_eps.
    tied_eps: float = 0.10
    #: Coverage weight for `ecov`, which maximises expected hits plus lambda
    #: times expected NEW-family coverage directly, rather than using structural
    #: diversity as a proxy for it. lambda = 0 reduces exactly to probability
    #: greedy, so the sweep contains its own null.
    ecov_lambda: float = 1.0
    #: Tunable-fidelity DIAGNOSTIC. None leaves the real surrogate alone. A float
    #: replaces the marginals with mu = y + N(0, (phi*sd(y))^2) and var to match:
    #: phi=0 is perfect information, large phi is noise, and it is calibrated at
    #: every setting by construction. Uses hidden labels, so results under it
    #: bound what a surrogate could supply and are never policy performance.
    fidelity_phi: float | None = None
    #: How the policy estimates its own hit threshold.
    #:
    #: "revealed" (default, and what every committed result used) takes the
    #: quantile of ALL revealed labels. That set is whatever the policy bought,
    #: and a policy that buys hits enriches it: measured on CHEMBL234_Ki,
    #: tau_hat inflates by +1.23 within 25 purchases and 0.0% of remaining
    #: candidates then clear it.
    #:
    #: "seed" freezes the estimate at the seed's quantile. The seed is a random
    #: sample, so it is unbiased for the pool, and it uses only revealed labels.
    #: Needed wherever p_hit must stay non-degenerate -- at high surrogate
    #: fidelity the inflated threshold drives p_hit to underflow and every
    #: probability-based policy goes blind.
    tau_hat_mode: str = "revealed"
    #: Within-family correlation of the synthetic surrogate's ERRORS, in [0, 1].
    #: Only read when `fidelity_phi` is set. 0 is independent per-compound error;
    #: 1 makes the error identical for every compound in a family. The marginal
    #: error variance is (fidelity_phi * sd(y))^2 at every rho, so this isolates
    #: error STRUCTURE from error SIZE.
    fidelity_rho: float = 0.0
    #: H10. Compress the SYNTHETIC surrogate's predictions for compounds in
    #: unsampled families toward their group mean by this factor, mimicking the
    #: GP's familiarity-dependent shrinkage. 1.0 leaves it alone; 0.5 halves the
    #: unfamiliar group's spread. Tests whether shrinkage ALONE reproduces
    #: below-chance allocation in an otherwise calibrated, unbiased surrogate.
    fidelity_shrink: float = 1.0
    #: H11. Dispersion correction applied to the REAL GP's acquisition score:
    #:
    #:   a(x) = mean_g + (mu(x) - mean_g) * (s_ref / (s_g + eps))^alpha
    #:
    #: with g the familiarity stratum (family sampled or not). alpha=0 is
    #: untouched mean greedy, alpha=1 equalises group spread to s_ref. Group
    #: means are PRESERVED, so this changes only dispersion -- the quantity E8
    #: measured -- and not the ranking within a stratum.
    shrink_alpha: float = 0.0
    #: Minimum members for a stratum to be rescaled, and a floor on its spread,
    #: so a tiny or near-constant group cannot be handed an enormous score.
    shrink_min_n: int = 20
    shrink_floor: float = 0.05
    #: H13/H14. Mean-displacement correction, applied with `shrink_alpha` as
    #:
    #:   a(x) = m_g + beta*(m_ref - m_g) + (mu(x) - m_g)*(s_ref/(s_g+eps))^alpha
    #:
    #: beta=0 preserves each stratum's mean (what E9 ran); beta=1 moves every
    #: stratum's mean onto the common reference. alpha=beta=0 is mean greedy.
    #:
    #: CAUTION, recorded because it constrains interpretation: E8 measured the
    #: GP as ALREADY overpredicting unfamiliar compounds, +0.255 against -0.041.
    #: Raising their mean further makes potency prediction LESS accurate. So
    #: beta is an ACQUISITION correction -- a deliberate change of selection
    #: preference -- not a predictive one, and with two strata it is close to an
    #: additive novelty bonus. `novelty_bonus` exists to measure that overlap
    #: rather than let it hide.
    shrink_beta: float = 0.0
    #: Control for the above: a flat additive bonus on compounds in unsampled
    #: families, in potency units. The plainest exploration mechanism there is.
    #: If the two-parameter correction cannot beat this, it is that mechanism
    #: wearing heavier notation.
    novelty_bonus: float = 0.0
    #: A trained ROSA policy: callable(features) -> score per candidate, plus
    #: the standardisation it was trained under. None means the policy is
    #: unavailable and the "rosa" acquisition cannot run.
    rosa: object | None = None
    lookahead: la.LookaheadConfig = field(default_factory=la.LookaheadConfig)
    #: Candidates every policy may consider in a round, or None for the whole
    #: pool. Exists so comparisons across pools of different sizes are fair.
    round_candidate_cap: int | None = None
    #: Settings for the published DAS policy. None takes its defaults.
    das: object | None = None
    #: Wide shortlist, sized so that essentially every reachable hit-bearing
    #: family is present in it.
    dpp_wide_relevance_size: int = 1000


@dataclass
class Dataset:
    name: str
    benchmark: str
    X: np.ndarray
    y: np.ndarray
    families: np.ndarray
    K: np.ndarray | None = None  # precomputed full kernel matrix (the surrogate)
    #: Diversity kernel for DPP. Defaults to K when unset.
    #:
    #: Separated because dpp_structural was passed the SURROGATE kernel as its
    #: similarity function, so swapping the surrogate silently changed what DPP
    #: means by "diverse" as well as what the GP predicts, confounding the two.
    #: Holding this at the baseline representation isolates the surrogate effect.
    K_div: np.ndarray | None = None
    censored: np.ndarray | None = None


def _seed_split(ds: Dataset, spec: CampaignSpec, rng: np.random.Generator):
    n = len(ds.y)
    k = min(max(8, spec.seed_size), n // 2)
    if spec.temporal_seed:
        # Rows arrive date-sorted, so the earliest k compounds are the project's
        # own history up to the cut: a genuine "what was known then" seed.
        seed = np.arange(k)
        pool = np.arange(k, n)
    else:
        perm = rng.permutation(n)
        seed, pool = perm[:k], perm[k:]
    return seed, pool


def run_campaign(
    ds: Dataset, policy: str, spec: CampaignSpec, seed: int
) -> list[dict]:
    """Run one campaign; return one record per batch."""
    rng = np.random.default_rng(seed)
    seed_idx, pool_idx = _seed_split(ds, spec, rng)

    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau

    labelled = list(seed_idx)
    remaining = np.array(pool_idx, dtype=int)

    seed_hit_fams = set(ds.families[seed_idx][is_hit[seed_idx]])
    seed_best = float(ds.y[seed_idx].max())

    model = TanimotoGP()
    records = []
    spent = 0
    found_hits = 0
    found_fams: set = set()
    best_so_far = seed_best
    n_rounds = spec.budget // spec.batch_size
    #: Built lazily, and only by DAS, which needs families as a class alphabet.
    das_engine = None
    fam_to_c = {f: i for i, f in enumerate(sorted(set(map(str, ds.families))))}
    fam_to_c = {f: fam_to_c[str(f)] for f in set(ds.families)}
    #: Families as integer indices. The composed objective needs per-family hit
    #: *counts* rather than a covered/not-covered set, because a concave reward
    #: asks how worked a family already is, not merely whether it has been
    #: opened. Those counts are rebuilt each round from revealed labels; see the
    #: policy-visible view inside the loop.
    fam_index = np.fromiter((fam_to_c[f] for f in ds.families),
                            dtype=int, count=len(ds.families))

    full_remaining = remaining
    for r in range(n_rounds):
        if len(full_remaining) == 0:
            break
        # Every policy considers the same candidates this round.
        #
        # Without this, comparisons across pools of different sizes are not
        # fair: greedy scores every remaining compound, while the planner
        # subsamples to its own candidate_cap because the joint posterior is
        # cubic in that number. On a 500-compound pool the planner sees all of
        # it; on a 5000-compound pool it sees 12%. Any experiment that varies
        # pool size then handicaps the planner in proportion, which is exactly
        # the shape of a result it might be used to claim.
        remaining = full_remaining
        if spec.round_candidate_cap and len(remaining) > spec.round_candidate_cap:
            remaining = np.sort(rng.choice(
                remaining, size=spec.round_candidate_cap, replace=False))
        batch = min(spec.batch_size, len(remaining))

        # What a policy is allowed to know about what has been found so far.
        #
        # The compounds are paid for, but "is this a hit" is a threshold call,
        # and `tau` is a quantile of the whole dataset including pool labels
        # nobody has bought. Classifying history with it and handing that to a
        # policy leaks the global threshold -- which `lookahead`'s own module
        # docstring forbids, and which the k-cover branches were doing while
        # their comments claimed to use revealed labels only. Every policy that
        # conditions on history now reads these, built with `tau_hat`; `is_hit`,
        # `tau` and `found_fams` are left to scoring and reporting, where the
        # evaluation threshold is the correct one.
        #
        # Rebuilt per round rather than accumulated, because `tau_hat` moves as
        # labels arrive and a running counter would mix thresholds across rounds.
        lab_idx = np.array(labelled, dtype=int)
        tau_hat = float(np.quantile(
            ds.y[seed_idx] if spec.tau_hat_mode == "seed" else ds.y[lab_idx],
            spec.hit_quantile,
        ))
        hit_hat = ds.y[lab_idx] >= tau_hat
        fam_counts = np.zeros(len(fam_to_c))
        np.add.at(fam_counts, fam_index[lab_idx][hit_hat], 1.0)
        covered_hat = set(ds.families[lab_idx][hit_hat])
        # Families with ANY revealed compound, hit or not. This is the
        # FAMILIARITY stratum E8 measured dispersion over, and it is not the
        # same as `covered_hat`, which needs a hit. Revealed labels only.
        sampled_fams = set(ds.families[lab_idx])
        seed_cov_hat = set(ds.families[seed_idx][ds.y[seed_idx] >= tau_hat])
        new_cov_hat = covered_hat - seed_cov_hat

        if policy == "random":
            chosen = acq.random_policy(rng, remaining, batch)
        elif policy == "oracle":
            chosen = acq.oracle_hits(ds.y[remaining], remaining, batch, tau)
        elif policy in ("das", "das_onestep"):
            # DAS carries its own k-NN classifier, so it never touches the GP.
            # Its label alphabet is: class 1 for "not a hit", class f+1 for a
            # hit in family f -- the mapping that makes "discovery in class c"
            # mean the same event the set-level utility counts.
            if das_engine is None:
                from trustmol.policies.das import DAS, DASConfig

                cfg = spec.das or DASConfig()
                if policy == "das_onestep":
                    cfg = replace(cfg, one_step=True)
                das_engine = DAS(ds.K, len(fam_to_c), cfg)
            lab = np.array(labelled, dtype=int)
            # V1.2 leak fix. This classified BOUGHT compounds with `is_hit`,
            # which uses `tau` -- the quantile of the FULL label vector, pool
            # labels included. Knowing that threshold is itself knowledge of
            # unbought labels, and every other policy had already been migrated
            # to `tau_hat`; DAS was missed. It appears in no E1-E10 headline, so
            # no published number changes, but the inconsistency was real.
            cls = np.array(
                [fam_to_c[ds.families[i]] + 1 if ds.y[i] >= tau_hat else 0
                 for i in lab],
                dtype=int,
            )
            chosen = das_engine.select(
                lab, cls, remaining, batch, spec.budget - spent, rng
            )
        else:
            train = np.array(labelled, dtype=int)
            mask = np.ones(len(train), dtype=bool)
            if ds.censored is not None:
                mask = ~ds.censored[train]
                if mask.sum() < 8:  # keep the fit well posed
                    mask = np.ones(len(train), dtype=bool)
            tr = train[mask]
            _use_synth = (
                spec.fidelity_phi is not None
                and policy not in ("rosa", "lookahead_kcover", "lookahead", "thompson", "qpo", "dpp", "ecovi", "ecovj")
            )
            if not _use_synth:
                model.fit_k(
                    ds.K[np.ix_(tr, tr)],
                    ds.y[tr],
                    optimize=(r % spec.refit_every == 0),
                )
            if policy == "rosa":
                # The trained set-level policy. It sees only what the surrogate
                # can supply at decision time, never a pool label.
                from trustmol.policies.rosa import build_state_features

                mu_r, var_r = model.predict_k(ds.K[np.ix_(remaining, tr)])
                feats = build_state_features(
                    ds.K[np.ix_(remaining, tr)], mu_r, np.sqrt(np.maximum(var_r, 1e-12)),
                    ds.y[tr], ds.families[tr], ds.families[remaining],
                )
                scores = spec.rosa(feats)
                chosen = remaining[np.argsort(-scores)[:batch]]
            elif policy == "lookahead_kcover":
                # The A+B cell of the ablation: lookahead planning for the
                # batch, plus the series-coverage reservation. The planner here
                # is *not* reliability-aware -- the learned error model exists
                # and is evaluated on its own, but never enters any value
                # function, so this cell is plan-for-hits beside reserve-for-
                # coverage. One pick goes
                # to an uncovered series while that constraint is unmet; the
                # planner allocates the rest. Keeping the two mechanisms on
                # separate picks is what makes the interaction readable -- if
                # they interfere, it shows as the planner doing worse with four
                # picks than it does with five.
                reserved: list[int] = []
                mu_c, var_c = model.predict_k(ds.K[np.ix_(remaining, tr)])
                if len(new_cov_hat) < spec.k_series:
                    fam_r = ds.families[remaining]
                    open_mask = np.array([f not in covered_hat for f in fam_r])
                    if open_mask.any():
                        score = np.where(
                            open_mask, mu_c + spec.ucb_beta * np.sqrt(var_c), -np.inf
                        )
                        reserved.append(int(remaining[int(np.argmax(score))]))
                rest = batch - len(reserved)
                rem2 = np.setdiff1d(remaining, np.asarray(reserved, dtype=int))
                picked = np.asarray(reserved, dtype=int)
                if rest > 0 and len(rem2) > 0:
                    plan = la.select(
                        ds.K, ds.y, tr, rem2, rest, tau_hat, model, spec.lookahead, rng,
                        rounds_left=n_rounds - r,
                    )
                    picked = np.concatenate([picked, np.asarray(plan, dtype=int)])
                chosen = picked
            elif policy == "lookahead":
                chosen = la.select(
                    ds.K, ds.y, tr, remaining, batch, tau_hat, model,
                    spec.lookahead, rng,
                    families=fam_index,
                    counts=fam_counts,
                    rounds_left=n_rounds - r,
                )
            elif policy in ("thompson", "qpo", "dpp"):
                # All three reason over the joint posterior across candidates,
                # which is cubic in candidate count, hence the shared cap.
                m = len(remaining)
                if m > spec.ts_candidate_cap:
                    sub = rng.choice(m, size=spec.ts_candidate_cap, replace=False)
                else:
                    sub = np.arange(m)
                cand = remaining[sub]
                K_st = ds.K[np.ix_(cand, tr)]
                K_ss = ds.K[np.ix_(cand, cand)]
                if policy == "thompson":
                    draws = model.posterior_samples_k(K_st, K_ss, batch, rng)
                    chosen = acq.thompson_from_draws(draws, cand)
                elif policy == "qpo":
                    draws = model.posterior_samples_k(
                        K_st, K_ss, spec.posterior_samples, rng
                    )
                    chosen = cand[bacq.qpo(draws, batch)]
                else:
                    mu, cov = model.posterior_covariance_k(K_st, K_ss)
                    chosen = cand[
                        bacq.dpp_greedy(
                            mu,
                            cov,
                            batch,
                            relevance_size=spec.dpp_relevance_size,
                            beta=spec.ucb_beta,
                        )
                    ]
            else:
                if not _use_synth:
                    mu, var = model.predict_k(ds.K[np.ix_(remaining, tr)])
                if spec.fidelity_phi is not None:
                    # ---------------------------------------------------------
                    # DIAGNOSTIC INTERVENTION. Uses hidden labels. NEVER a
                    # deployable result; any number produced under this flag is
                    # an upper bound on what a real surrogate could supply, not
                    # a policy's performance.
                    #
                    # Replaces the GP's marginals with a CALIBRATED synthetic
                    # surrogate of known fidelity:
                    #
                    #     mu = y + eps,  eps ~ N(0, (phi * sd(y))^2),  var = same
                    #
                    # phi = 0 is perfect information; large phi is noise. It is
                    # calibrated by construction, which is deliberate: it varies
                    # ACCURACY while holding CALIBRATION correct, so a result
                    # here cannot be confounded with miscalibration.
                    #
                    # Noise is drawn from a generator keyed to (seed, round),
                    # not the campaign rng, so the policy's own random stream is
                    # bit-identical to a run without this flag.
                    # phi sets the error MAGNITUDE, rho its STRUCTURE:
                    #
                    #   mu = y + phi*s_y*( sqrt(rho)*z_f(i) + sqrt(1-rho)*eps_i )
                    #
                    # z_f is one draw shared by every compound in family f, eps_i
                    # is per compound, both standard normal, so
                    # Var(mu - y) = (phi*s_y)^2 for EVERY rho. Correlation is
                    # therefore varied with the marginal error variance held
                    # fixed, and any effect is attributable to structure rather
                    # than to size.
                    #
                    # rho > 0 lets the surrogate be wrong about a whole family at
                    # once -- overrating a scaffold and pulling the policy back
                    # into it repeatedly. That is the hypothesised mechanism
                    # behind concentration, and it is NOT the same thing as the
                    # posterior covariance tested in E6: that was the model's
                    # ESTIMATE of dependence, this is how the model is actually
                    # WRONG.
                    #
                    # The generator is keyed to (seed, round), not to the policy,
                    # and the draws below are indexed by COMPOUND IDENTITY, so
                    # every arm at a given (seed, round) sees the same noise on
                    # any compound both still hold. Verified by
                    # scripts/v1_verify_noise.py.
                    #
                    # This was wrong until the V1 audit caught it: the draw was
                    # `len(remaining)` values assigned by position, so once two
                    # arms had bought different compounds the same compound got
                    # different noise. Only round 0 was matched. E7 and E9 were
                    # rerun after the fix.
                    sd_f = float(spec.fidelity_phi * np.std(ds.y))
                    frng = np.random.default_rng((seed + 1) * 1_000_003 + r)
                    if sd_f <= 0.0:
                        mu = ds.y[remaining].astype(float).copy()
                        var = np.full(len(remaining), 1e-12)
                    else:
                        rho = float(spec.fidelity_rho)
                        # COMMON RANDOM NUMBERS, by compound identity. Both
                        # draws are FULL-LENGTH and fixed-size -- one value per
                        # compound in the dataset, one per family -- then
                        # indexed. Drawing `len(remaining)` values instead, as
                        # this did before the V1 audit, makes the draw size and
                        # therefore the assignment depend on what a policy has
                        # already bought, so two arms gave the same compound
                        # different noise from round 1 onward.
                        eps_all = frng.standard_normal(len(ds.y))
                        zf_all = frng.standard_normal(len(fam_to_c))
                        eps = eps_all[remaining]
                        if rho > 0.0:
                            shared = zf_all[fam_index[remaining]]
                            noise = np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * eps
                        else:
                            noise = eps
                        mu = ds.y[remaining] + sd_f * noise
                        var = np.full(len(remaining), sd_f**2)
                    if spec.fidelity_shrink != 1.0:
                        # H10: give the synthetic surrogate the one property the
                        # real GP has that y+noise cannot -- compressed spread in
                        # unfamiliar families. Group MEANS are preserved, so this
                        # adds shrinkage without adding bias.
                        unf_s = np.array(
                            [f not in sampled_fams for f in ds.families[remaining]]
                        )
                        if unf_s.sum() >= 2:
                            m_u = mu[unf_s].mean()
                            mu[unf_s] = m_u + (mu[unf_s] - m_u) * spec.fidelity_shrink
                if spec.novelty_bonus != 0.0:
                    # The plain-exploration control: a flat additive bonus for
                    # being in an unsampled family. No strata, no rescaling.
                    mu = mu + spec.novelty_bonus * np.array(
                        [f not in sampled_fams for f in ds.families[remaining]],
                        dtype=float,
                    )
                if spec.shrink_alpha > 0.0 or spec.shrink_beta > 0.0:
                    # H11: reverse the compression E8 measured. Rescale each
                    # familiarity stratum's spread toward a common reference
                    # while holding its mean fixed, so only DISPERSION changes.
                    # alpha = 0 is untouched mean greedy by construction.
                    unf_c = np.array(
                        [f not in sampled_fams for f in ds.families[remaining]]
                    )
                    groups = [~unf_c, unf_c]
                    sds, mns = [], []
                    for gmask in groups:
                        if gmask.sum() >= spec.shrink_min_n:
                            sds.append(max(float(mu[gmask].std()), spec.shrink_floor))
                            mns.append(float(mu[gmask].mean()))
                        else:
                            sds.append(np.nan)
                            mns.append(np.nan)
                    ok = [s_ for s_ in sds if np.isfinite(s_)]
                    if len(ok) == 2:
                        s_ref = float(np.mean(ok))
                        m_ref = float(np.mean([m for m in mns if np.isfinite(m)]))
                        mu = mu.copy()
                        for gmask, s_g, m_g in zip(groups, sds, mns):
                            if np.isfinite(s_g) and gmask.sum() > 0:
                                scale = (s_ref / s_g) ** spec.shrink_alpha
                                mu[gmask] = (
                                    m_g
                                    + spec.shrink_beta * (m_ref - m_g)
                                    + (mu[gmask] - m_g) * scale
                                )
                if policy == "greedy":
                    chosen = acq.greedy(mu, remaining, batch)
                elif policy == "ucb":
                    chosen = acq.ucb(mu, var, remaining, batch, beta=spec.ucb_beta)
                elif policy in ("greedy_explore", "greedy_randpick"):
                    # Is the reservation rule's gain about COVERAGE or about
                    # EXPLORATION? It reserves one pick per round for the best
                    # UCB among *uncovered families* and gains on both axes --
                    # 48.21 hits against greedy's 47.40, 2.74 families against
                    # 2.47. Two mechanisms are tangled in that pick: it is
                    # exploratory (UCB, not mean) and it is directed at an
                    # uncovered family.
                    #
                    # These two cells untangle them by keeping the one-pick
                    # budget and removing the family direction:
                    #
                    #   greedy_explore   reserve 1 pick for the best UCB in the
                    #                    whole pool, ignoring families entirely
                    #   greedy_randpick  reserve 1 pick uniformly at random, so
                    #                    the slot is spent but carries neither
                    #                    exploration value nor direction
                    #
                    # If greedy_explore matches greedy_kcover on hits, the
                    # family-awareness contributes nothing to yield and only
                    # moves the coverage metric -- the "diversity" mechanism
                    # would then be exploration wearing a diversity costume.
                    # If greedy_randpick also matches, even the exploration is
                    # irrelevant and the gain is simply from not spending every
                    # pick on the argmax.
                    if policy == "greedy_explore":
                        res = int(remaining[int(np.argmax(
                            mu + spec.ucb_beta * np.sqrt(var)))])
                    else:
                        res = int(remaining[rng.integers(len(remaining))])
                    chosen_list = [res]
                    for j in np.argsort(-mu):
                        if len(chosen_list) >= batch:
                            break
                        cand = int(remaining[j])
                        if cand not in chosen_list:
                            chosen_list.append(cand)
                    chosen = np.array(chosen_list, dtype=int)
                elif policy.startswith("greedy_kcover"):
                    # A trailing digit overrides the target, e.g. greedy_kcover3
                    # aims at 3 series. Evaluating a k=2 policy at k=3 is not a
                    # test of the heuristic, it is a test of the wrong policy.
                    suffix = policy[len("greedy_kcover"):]
                    k_target = int(suffix) if suffix.isdigit() else spec.k_series
                    # The obvious engineering answer to a series constraint, and
                    # the baseline any clever method has to beat: while fewer
                    # than k series are covered, spend one pick per round on the
                    # best-looking compound from a series not yet covered, and
                    # fill the rest greedily. Uses only revealed labels, and
                    # now genuinely so: `covered_hat` classifies paid-for
                    # compounds with `tau_hat`, where `found_fams` classified
                    # them with the full-dataset `tau`.
                    chosen_list: list[int] = []
                    if len(new_cov_hat) < k_target:
                        fam_r = ds.families[remaining]
                        open_mask = np.array([f not in covered_hat for f in fam_r])
                        if open_mask.any():
                            score = np.where(
                                open_mask, mu + spec.ucb_beta * np.sqrt(var), -np.inf
                            )
                            chosen_list.append(int(remaining[int(np.argmax(score))]))
                    fill = batch - len(chosen_list)
                    if fill > 0:
                        order = np.argsort(-mu)
                        for j in order:
                            cand = int(remaining[j])
                            if cand not in chosen_list:
                                chosen_list.append(cand)
                            if len(chosen_list) == batch:
                                break
                    chosen = np.array(chosen_list, dtype=int)
                elif policy.startswith("greedy_tied"):
                    # Diversity bought inside the statistical tie, so its yield
                    # cost is bounded by construction rather than by a count.
                    #
                    # Greedy takes the top b by predicted potency. But the
                    # ranking is weak at this budget -- rho 0.274 within a
                    # dataset from a 100-compound seed -- so many compounds are
                    # statistically indistinguishable at the top. Measured: the
                    # yield plateau, where swapping 18 of 100 purchases costs
                    # 0.01 hits (04abeb9).
                    #
                    # Define the tied set at threshold tau_hat:
                    #
                    #   T = { x : P(hit|x) >= max_x' P(hit|x') - eps }
                    #
                    # An ABSOLUTE margin, not a relative one. The relative form
                    # p >= (1-eps) * p_max was tried first and is wrong,
                    # because hit probabilities saturate: at p_max = 0.999 it
                    # admits almost nothing, at p_max = 0.01 almost everything.
                    # Measured on FXA it left 1 candidate of 915 tied at
                    # eps = 0.1 and the policy degenerated to greedy.
                    #
                    # With an absolute margin, substituting any member of T for
                    # the argmax costs at most eps expected hits, so over B
                    # assays the expected yield given up is at most B * eps
                    # whatever is done inside T. eps is then denominated in
                    # hits per assay: eps = 0.05 over 100 assays risks at most
                    # 5 hits. The bound assumes nothing about family structure.
                    #
                    # Two properties the existing policies do not have. It is
                    # ADAPTIVE: a sharp ranking makes T small and the policy
                    # collapses to greedy, while a flat one makes T large and
                    # coverage comes nearly free -- the diversity budget is
                    # sized by the model's own uncertainty instead of fixed at
                    # one pick per round like greedy_kcover. And it is
                    # UNBOUNDED IN COUNT but BOUNDED IN COST, which is the
                    # opposite of the composed planner that failed: that one
                    # kept buying coverage with no cost ceiling, which is why
                    # it paid 2.4 to 5.9 hits for nothing (9836d43).
                    suffix = policy[len("greedy_tied"):]
                    eps = float(suffix) / 100.0 if suffix.isdigit() else spec.tied_eps
                    sd_r = np.sqrt(np.maximum(var, 1e-12))
                    if eps <= 0.0:
                        # Φ((μ - τ̂) / σ) is strictly increasing in z = (μ - τ̂) / σ;
                        # ranking directly on z avoids float64 CDF saturation ties.
                        z = (mu - tau_hat) / sd_r
                        chosen = remaining[np.argsort(-z)[:batch]]
                    else:
                        p_hit = _norm.sf((tau_hat - mu) / sd_r)
                        pmax = float(p_hit.max())
                        tied = np.where(p_hit >= pmax - eps)[0]
                        if len(tied) < batch:
                            tied = np.argsort(-p_hit)[:batch]
                        # Inside the tie, prefer compounds that open a family not
                        # yet covered; order by P(hit) so the tie-break never costs
                        # more than the tie allows.
                        fam_t = ds.families[remaining[tied]]
                        order = tied[np.argsort(-p_hit[tied])]
                        fam_o = ds.families[remaining[order]]
                        picked_l: list[int] = []
                        seen_f = set(covered_hat)
                        for j, f in zip(order, fam_o):
                            if len(picked_l) >= batch:
                                break
                            if f not in seen_f:
                                seen_f.add(f)
                                picked_l.append(int(j))
                        for j in order:  # fill the rest by P(hit), still inside T
                            if len(picked_l) >= batch:
                                break
                            if int(j) not in picked_l:
                                picked_l.append(int(j))
                        chosen = remaining[np.asarray(picked_l, dtype=int)]
                elif policy.startswith("ecov"):
                    # Maximise the EVALUATION METRIC directly instead of using
                    # structural diversity as a proxy for it. Every diversity
                    # mechanism in this repository optimises something else --
                    # a determinant, a reserved slot, a repulsion kernel -- and
                    # hopes coverage follows. This one differentiates expected
                    # coverage itself.
                    #
                    # Under independent hit outcomes the expected number of NEW
                    # families a batch S opens is
                    #
                    #     E[C(S)] = sum_f 1[f uncovered] * (1 - prod_{x in S_f} (1 - p_x))
                    #
                    # whose marginal gain from adding x to a partial batch is
                    #
                    #     dC(x|S) = 1[f_x uncovered] * p_x * prod_{j in S_f_x} (1 - p_j)
                    #
                    # The product term is the discount that makes a second buy
                    # from the same family worth less than the first, which is
                    # the behaviour kcover hard-codes as "one reserved pick" and
                    # DPP approximates with a repulsion kernel. Here it falls
                    # out of the objective.
                    #
                    # Independence is an ASSUMPTION, and a wrong one: the GP
                    # posterior is correlated by construction. It is stated here
                    # so the joint-posterior version is a clean swap of this one
                    # term rather than a different policy.
                    #
                    # Scored on the policy's own view: p_hit uses tau_hat, and
                    # "uncovered" uses covered_hat, both from revealed labels.
                    # THE DEPENDENCE ABLATION. Three variants, differing in one
                    # term only:
                    #
                    #   ecov    independence, analytic marginals, full pool
                    #   ecovi   independence, MC marginals, capped shortlist
                    #   ecovj   JOINT, MC marginals, capped shortlist
                    #
                    # `ecovi` exists because `ecovj` needs the cubic-cost
                    # shortlist and Monte Carlo marginals. Comparing `ecovj` to
                    # `ecov` would confound the dependence model with the
                    # candidate restriction and the estimator; comparing it to
                    # `ecovi` does not. Both consume one rng.choice and one
                    # posterior draw per round at the same point, so for a given
                    # (dataset, seed, round) they see the SAME shortlist and the
                    # SAME samples, and their p_x are identical by construction.
                    # Only the formation of dC differs:
                    #
                    #   independent  dC = p_x * prod_j (1 - p_j)
                    #   joint        dC = P(x hits AND no picked j in f_x hits)
                    #
                    # Both equal p_x for a family with nothing picked yet, so
                    # the arms can only diverge once a batch revisits a family.
                    lam = spec.ecov_lambda
                    mode = policy[len("ecov"):]
                    if mode in ("i", "j"):
                        m_ = len(remaining)
                        sub_e = (
                            rng.choice(m_, size=spec.ts_candidate_cap, replace=False)
                            if m_ > spec.ts_candidate_cap
                            else np.arange(m_)
                        )
                        pool_r = remaining[sub_e]
                        draws_e = model.posterior_samples_k(
                            ds.K[np.ix_(pool_r, tr)],
                            ds.K[np.ix_(pool_r, pool_r)],
                            spec.posterior_samples,
                            rng,
                        )
                        hit_d = draws_e >= tau_hat          # (samples, candidates)
                        p_hit = hit_d.mean(axis=0)
                    else:
                        pool_r = remaining
                        hit_d = None
                        sd_r = np.sqrt(np.maximum(var, 1e-12))
                        p_hit = _norm.sf((tau_hat - mu) / sd_r)
                    fam_c = ds.families[pool_r]
                    is_cov = np.array([f in covered_hat for f in fam_c])
                    taken = np.zeros(len(pool_r), dtype=bool)
                    picks: list[int] = []
                    surv: dict = {}   # independent: family -> prod (1 - p)
                    alive: dict = {}  # joint: family -> sample mask, no hit yet
                    for _ in range(batch):
                        if mode == "j":
                            disc = p_hit.copy()
                            for f_a, a_mask in alive.items():
                                cols = np.flatnonzero(fam_c == f_a)
                                if len(cols):
                                    disc[cols] = (
                                        hit_d[:, cols] & a_mask[:, None]
                                    ).mean(axis=0)
                        else:
                            disc = p_hit * np.array(
                                [surv.get(f, 1.0) for f in fam_c]
                            )
                        disc[is_cov] = 0.0
                        score = p_hit + lam * disc
                        score[taken] = -np.inf
                        j = int(np.argmax(score))
                        taken[j] = True
                        picks.append(j)
                        f = fam_c[j]
                        if mode == "j":
                            prev = alive.get(f)
                            alive[f] = (
                                ~hit_d[:, j] if prev is None else prev & ~hit_d[:, j]
                            )
                        else:
                            surv[f] = surv.get(f, 1.0) * (1.0 - float(p_hit[j]))
                    chosen = pool_r[np.asarray(picks, dtype=int)]
                elif policy in ("dpp_struct", "dpp_struct_wide"):
                    # The wide variant uses a shortlist large enough to contain
                    # essentially all reachable hit-bearing families (see
                    # scripts/diagnose_relevance_set.py), testing whether family
                    # coverage can be bought by widening rather than by changing
                    # the objective — and what that costs in hits.
                    rsize = (
                        spec.dpp_wide_relevance_size
                        if policy == "dpp_struct_wide"
                        else spec.dpp_relevance_size
                    )
                    # Only a relevance-set-sized similarity block is needed, so
                    # this sees the whole pool rather than a capped subset.
                    local = bacq.dpp_structural(
                        mu,
                        np.sqrt(var),
                        lambda rel, _D=(ds.K_div if ds.K_div is not None else ds.K): (
                            _D[np.ix_(remaining[rel], remaining[rel])]),
                        batch,
                        relevance_size=rsize,
                        beta=spec.ucb_beta,
                        alpha=spec.dpp_alpha,
                    )
                    chosen = remaining[local]
                else:
                    raise ValueError(f"unknown policy {policy!r}")

        chosen = np.asarray(chosen, dtype=int)
        spent += len(chosen)
        labelled.extend(chosen.tolist())
        # Retire the purchase from the whole pool, not from this round's
        # shortlist, which is rebuilt next round.
        full_remaining = np.setdiff1d(full_remaining, chosen, assume_unique=False)
        remaining = full_remaining

        found_hits += int(is_hit[chosen].sum())
        found_fams |= set(ds.families[chosen][is_hit[chosen]]) - seed_hit_fams
        best_so_far = max(best_so_far, float(ds.y[chosen].max()))

        records.append(
            {
                "dataset": ds.name,
                "benchmark": ds.benchmark,
                "policy": policy,
                "seed": seed,
                "budget_spent": spent,
                "hits_found": found_hits,
                "families_found": len(found_fams),
                "best_potency": round(best_so_far, 4),
                "gain_over_seed": round(best_so_far - seed_best, 4),
                # The compounds actually bought. Logged so that a change of
                # objective is a re-scoring rather than a re-run: every metric
                # below is recoverable from these indices plus the dataset.
                "selected": ";".join(str(int(i)) for i in chosen),
            }
        )
    return records
