"""E11b: four separable properties, and a properly trained neural surrogate.

E11 found that all three surrogates concentrate below conditional chance while
the MLP ensemble showed NO aggregate dispersion compression (sd_unf/sd_fam =
1.154). That was read as "compression is not necessary". The reading is too
strong, for two reasons.

FIRST, aggregate dispersion is only one of four distinguishable properties, and
a model can exclude unfamiliar chemistry from the selected tail through any of
them:

    dispersion            overall spread of predictions within a stratum
    mean displacement     difference in average prediction between strata
    tail competitiveness  share of the TOP-k that is unfamiliar
    tail accuracy         hit rate among the top-k, by stratum

Only the first was measured. A model whose unfamiliar predictions are widely
spread but never high enough to reach the top-k is excluded just as completely
as one that compresses them. The defensible claim from E11 was only that
AGGREGATE dispersion compression is not necessary. This measures all four.

SECOND, that MLP was deliberately small -- three 64-unit nets, 40 iterations --
after a full-capacity version ran at ~75 minutes per dataset. It is the weakest
arm on the primary task. A badly fitted model can concentrate for uninteresting
reasons, so `mlp_big` is added here with a prespecified COMPETENCE CRITERION: if
it cannot come within 15% of the GP's hit yield, it is not evidence about neural
surrogates and is reported as inconclusive rather than as a counterexample.

Its early stopping validates on a split of the REVEALED labels only, so no
unbought label reaches the model.

PRE-REGISTERED, before the run:
  H17  the phenomenon persists for a COMPETENT neural surrogate.
  H18  if it does, which of the four properties carries it. If `mlp_big` shows
       no compression but a depressed unfamiliar share of the top-k, then
       TAIL EXCLUSION is the general property and dispersion is one route to it.
  H19  if `mlp_big` DOES compress, the E11 counterexample was an artifact of
       undertrained capacity and the dissociation weakens.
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
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split  # noqa: E402
from trustmol.models.surrogate import TanimotoGP, tanimoto  # noqa: E402

N_SEEDS = 5
TOPK_FRAC = 0.05
PARTS = ROOT / "artifacts" / "e11b_parts"


def make(which: str):
    if which == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                  n_jobs=1, random_state=0)

        def fp(Xtr, ytr, Xte):
            m.fit(Xtr, ytr)
            P = np.stack([t.predict(Xte) for t in m.estimators_])
            return P.mean(axis=0), P.var(axis=0)
        return fp
    from sklearn.neural_network import MLPRegressor
    if which == "mlp_small":
        cfg = dict(hidden_layer_sizes=(64,), max_iter=40, early_stopping=False,
                   learning_rate_init=0.02)
        n = 3
    else:  # mlp_big -- properly trained, early stopping on REVEALED labels only
        cfg = dict(hidden_layer_sizes=(256, 128), max_iter=400,
                   early_stopping=True, validation_fraction=0.15,
                   n_iter_no_change=12, learning_rate_init=0.003)
        n = 3
    nets = [MLPRegressor(random_state=i, **cfg) for i in range(n)]

    def fp(Xtr, ytr, Xte):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = []
            for net in nets:
                net.fit(Xtr, ytr)
                P.append(net.predict(Xte))
        P = np.stack(P)
        return P.mean(axis=0), P.var(axis=0)
    return fp


def run(ds, which: str, seed: int) -> dict:
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau
    si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
    si, pi = np.asarray(si, int), np.asarray(pi, int)
    labelled, remaining = list(si), pi.copy()
    sampled = set(ds.families[si])
    seed_cov = set(ds.families[si][is_hit[si]])
    found_h, found_f = 0, set()
    gp = TanimotoGP() if which == "gp" else None
    fp = None if which == "gp" else make(which)
    acc: dict = {k: [] for k in ("sd_f", "sd_u", "mu_f", "mu_u",
                                 "tail_unf", "pool_unf", "tail_hit_f", "tail_hit_u")}
    r = 0
    while r < spec.budget // spec.batch_size and len(remaining):
        tr = np.array(labelled, dtype=int)
        if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
            tr = tr[~ds.censored[tr]]
        if which == "gp":
            gp.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
            mu, _ = gp.predict_k(ds.K[np.ix_(remaining, tr)])
        else:
            mu, _ = fp(ds.X[tr], ds.y[tr], ds.X[remaining])
        unf = np.array([f not in sampled for f in ds.families[remaining]])
        hit = is_hit[remaining]
        if unf.sum() >= 20 and (~unf).sum() >= 20:
            acc["sd_f"].append(float(mu[~unf].std()))
            acc["sd_u"].append(float(mu[unf].std()))
            acc["mu_f"].append(float(mu[~unf].mean()))
            acc["mu_u"].append(float(mu[unf].mean()))
            k = max(5, int(TOPK_FRAC * len(mu)))
            top = np.argsort(-mu)[:k]
            acc["tail_unf"].append(float(unf[top].mean()))
            acc["pool_unf"].append(float(unf.mean()))
            tf, tu = top[~unf[top]], top[unf[top]]
            if len(tf):
                acc["tail_hit_f"].append(float(hit[tf].mean()))
            if len(tu):
                acc["tail_hit_u"].append(float(hit[tu].mean()))
        chosen = remaining[np.argsort(-mu)[: min(spec.batch_size, len(remaining))]]
        for g in chosen:
            sampled.add(ds.families[g])
        found_h += int(is_hit[chosen].sum())
        found_f |= set(ds.families[chosen][is_hit[chosen]]) - seed_cov
        labelled.extend(int(x) for x in chosen)
        remaining = np.setdiff1d(remaining, chosen)
        r += 1
    out = dict(dataset=ds.name, surrogate=which, seed=seed,
               hits=found_h, families=len(found_f))
    for k, v in acc.items():
        out[k] = float(np.mean(v)) if v else np.nan
    return out


def one(name: str) -> str:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    arms = os.environ.get("E11B_ARMS", "gp,rf,mlp_small,mlp_big").split(",")
    rows = [run(ds, w, s) for w in arms for s in range(N_SEEDS)]
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    print(f"E11b: {len(names)} datasets x {N_SEEDS} seeds, {w} workers "
          f"({len(todo)} to run)", flush=True)
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    t0 = time.time()
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed({ex.submit(one, n): n for n in todo}):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    df.to_csv(ROOT / "artifacts" / "e11b_tail.csv", index=False)
    print(f"\n{len(names)} datasets in {time.time() - t0:.0f}s")
    g = df.groupby("surrogate").mean(numeric_only=True)
    g["sd_ratio"] = g.sd_u / g.sd_f
    g["mean_gap"] = g.mu_u - g.mu_f
    g["tail_vs_pool"] = g.tail_unf / g.pool_unf
    print(g[["hits", "families", "sd_ratio", "mean_gap", "pool_unf",
             "tail_unf", "tail_vs_pool", "tail_hit_f", "tail_hit_u"]].round(3).to_string())
    gp_h = g.loc["gp", "hits"]
    print("\n  COMPETENCE CRITERION (pre-registered): within 15% of GP hit yield")
    for s in g.index:
        ok = g.loc[s, "hits"] >= 0.85 * gp_h
        print(f"    {s:<10} {g.loc[s, 'hits']:6.2f} hits  "
              f"{'COMPETENT' if ok else 'NOT competent -- inconclusive as evidence'}")


if __name__ == "__main__":
    main()
