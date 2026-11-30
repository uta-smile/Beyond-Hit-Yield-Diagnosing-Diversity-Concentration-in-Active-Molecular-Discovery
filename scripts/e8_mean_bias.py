"""E8: is the GP's predictive MEAN biased against unfamiliar chemistry?

E7 killed the error hypothesis: across a 64-fold range of error magnitude and
every level of family-correlated error, a calibrated synthetic surrogate leaves
ecov ABOVE conditional chance, while the real GP leaves it at 0.476.

The overconfidence hypothesis that replaced it is refuted by arithmetic, not by
experiment. `acq.greedy` is `argsort(-mu)` and never receives sigma, so scaling
reported uncertainty cannot change a single mean-greedy selection -- yet
mean greedy concentrates MORE than ecov (0.270 vs 0.476). Any explanation that
runs through reported uncertainty cannot account for the policy that ignores it.

That forces the explanation into the predictive MEAN, and there is a structural
reason to expect it there. The synthetic surrogate was `y + noise`: it carries a
noisy version of the true signal EVERYWHERE, including families nobody has
sampled. A GP has no such guarantee. With no neighbours in an unfamiliar family,
its posterior mean reverts toward the prior, so unfamiliar compounds are ranked
by absence of evidence rather than by predicted potency. That is a bias in the
mean, it is invisible to any uncertainty intervention, and it would affect every
policy that ranks by mu or by any monotone function of it.

WHAT THIS MEASURES, pool-wide and per round, which no existing log holds:

    bias            E[mu - y], split by whether the family has been sampled
    discrimination  within-group AUROC: can it rank hits inside each group
    sigma           whether unfamiliar regions get appropriately wider intervals
    OPPORTUNITY     of the top-`batch` candidates by mu, how many are unfamiliar
    THE RANK TEST   P( mu of an unfamiliar-family HIT > mu of a familiar-family
                    NON-hit ). At 0.5 the GP is indifferent. Below 0.5 it ranks
                    real hits in new chemistry BELOW known misses in old
                    chemistry, and a greedy policy can never reach them. This is
                    the statistic that would explain BOTH policies at once.

Everything here is evaluation-only: true labels are read for scoring and never
reach the policy, which runs ordinary mean greedy.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import concurrent.futures as cf  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split  # noqa: E402
from trustmol.models.surrogate import TanimotoGP, tanimoto  # noqa: E402

N_SEEDS = 5
PARTS = ROOT / "artifacts" / "e8_parts"


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos = label.astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rank_test(mu: np.ndarray, hit: np.ndarray, unfam: np.ndarray) -> float:
    """P(mu of an unfamiliar HIT > mu of a familiar NON-hit). 0.5 = indifferent."""
    a = mu[unfam & hit]
    b = mu[(~unfam) & (~hit)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    if len(a) * len(b) > 4_000_000:            # cap the pairwise cost
        rng = np.random.default_rng(0)
        a = rng.choice(a, min(len(a), 2000), replace=False)
        b = rng.choice(b, min(len(b), 2000), replace=False)
    return float((a[:, None] > b[None, :]).mean())


def one(name: str) -> str:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau
    rows = []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(s)
        seed_idx, pool_idx = _seed_split(ds, spec, rng)
        seed_idx, pool_idx = np.asarray(seed_idx, int), np.asarray(pool_idx, int)
        labelled = list(seed_idx)
        remaining = pool_idx.copy()
        sampled = set(ds.families[seed_idx])
        model = TanimotoGP()
        for r in range(spec.budget // spec.batch_size):
            if len(remaining) == 0:
                break
            tr = np.array(labelled, dtype=int)
            if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                tr = tr[~ds.censored[tr]]
            model.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
            mu, var = model.predict_k(ds.K[np.ix_(remaining, tr)])
            sd = np.sqrt(np.maximum(var, 1e-12))
            unf = np.array([f not in sampled for f in ds.families[remaining]])
            hit = is_hit[remaining]
            y = ds.y[remaining]
            # Max similarity to anything already revealed: a continuous
            # familiarity measure, since family membership is coarse.
            maxsim = ds.K[np.ix_(remaining, tr)].max(axis=1)
            top = np.argsort(-mu)[: spec.batch_size]
            rows.append(dict(
                dataset=name, seed=s, round=r,
                n_pool=len(remaining), n_unfam=int(unf.sum()),
                bias_fam=float((mu - y)[~unf].mean()) if (~unf).any() else np.nan,
                bias_unfam=float((mu - y)[unf].mean()) if unf.any() else np.nan,
                sd_fam=float(sd[~unf].mean()) if (~unf).any() else np.nan,
                sd_unfam=float(sd[unf].mean()) if unf.any() else np.nan,
                auroc_fam=auroc(mu[~unf], hit[~unf]) if (~unf).sum() > 1 else np.nan,
                auroc_unfam=auroc(mu[unf], hit[unf]) if unf.sum() > 1 else np.nan,
                maxsim_fam=float(maxsim[~unf].mean()) if (~unf).any() else np.nan,
                maxsim_unfam=float(maxsim[unf].mean()) if unf.any() else np.nan,
                topk_unfam=int(unf[top].sum()),
                hitrate_unfam=float(hit[unf].mean()) if unf.any() else np.nan,
                hitrate_fam=float(hit[~unf].mean()) if (~unf).any() else np.nan,
                rank_test=rank_test(mu, hit, unf),
            ))
            chosen = remaining[top]
            for g in chosen:
                sampled.add(ds.families[g])
            labelled.extend(int(x) for x in chosen)
            remaining = np.setdiff1d(remaining, chosen)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    print(f"E8: {len(names)} datasets x {N_SEEDS} seeds, {w} workers "
          f"({len(todo)} to run)", flush=True)
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in tqdm(cf.as_completed({ex.submit(one, n): n for n in todo}),
                          total=len(todo), desc="datasets"):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    df.to_csv(ROOT / "artifacts" / "e8_mean_bias.csv", index=False)
    print(f"\nwrote artifacts/e8_mean_bias.csv ({len(df)} rows)")

    print("\n=== GP predictive MEAN, familiar vs unfamiliar families ===")
    print(f"  bias E[mu - y]   familiar {df.bias_fam.mean():+.3f}   "
          f"unfamiliar {df.bias_unfam.mean():+.3f}   "
          f"gap {df.bias_unfam.mean() - df.bias_fam.mean():+.3f}")
    print(f"  reported sd      familiar {df.sd_fam.mean():.3f}    "
          f"unfamiliar {df.sd_unfam.mean():.3f}")
    print(f"  within-group AUROC  familiar {df.auroc_fam.mean():.3f}   "
          f"unfamiliar {df.auroc_unfam.mean():.3f}")
    print(f"  max similarity to revealed  familiar {df.maxsim_fam.mean():.3f}   "
          f"unfamiliar {df.maxsim_unfam.mean():.3f}")
    print(f"\n  THE RANK TEST  P(mu of unfamiliar HIT > mu of familiar NON-hit)")
    print(f"    {df.rank_test.mean():.3f}   (0.5 = indifferent, "
          f"<0.5 = new-chemistry hits ranked below old-chemistry misses)")
    print(f"\n  of the {SPEC.batch_size} picked per round by mu, unfamiliar: "
          f"{df.topk_unfam.mean():.2f}")
    print(f"  pool composition: {100 * (df.n_unfam / df.n_pool).mean():.1f}% "
          f"of candidates are in unfamiliar families")


if __name__ == "__main__":
    main()
