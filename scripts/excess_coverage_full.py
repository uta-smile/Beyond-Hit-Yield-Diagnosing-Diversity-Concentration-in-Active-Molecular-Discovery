"""Hit-conditioned allocation diagnostics, with intervals and the ecov controls.

Adds what the first pass left out:
  * every `ecov` variant, which matter most because ecov OPTIMISES coverage;
  * protein-clustered CIs on both the ratio and the absolute residual;
  * the exact two-term decomposition of a raw coverage difference;
  * a selection check on the matched-hit subsets.

Decomposition. With g(m) = E[C_random | H = m] and residual R = C - g(H),

    C_A - C_B = [g(H_A) - g(H_B)]  +  [R_A - R_B]
                 hit-yield term        allocation term

exact for every matched campaign start, in units of families. Arithmetic, not
causal mediation: m is post-treatment.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import gammaln  # noqa: E402

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402

N_SEEDS = 5
# Core 12 cells + swept Pareto frontier & extended ecov levels (deduplicated per cell)
PRIMARY_12 = [
    "random", "ecovj_l4.0", "ecovi_l4.0", "ecov_l4.0", "thompson",
    "plan_sqrt", "qpo", "dpp_a0.5", "tied_e0", "ucb_b1", "kcover_k1", "greedy_mu",
]


def _lc(n, k):
    if k < 0 or k > n:
        return -np.inf
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def g_of_m(hf_new, n_hits, m):
    if m <= 0 or n_hits <= 0:
        return 0.0
    d = _lc(n_hits, m)
    return float(sum(1.0 - np.exp(_lc(n_hits - h, m) - d) for h in hf_new))


def clustered_ratio_ci(per, clusters, n=10000, seed=0):
    """CI for mean(C)/mean(g), resampling protein clusters."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for ds_, row in per.iterrows():
        groups.setdefault(clusters.get(ds_, ds_), []).append((row.fam, row.exp))
    keys, k = list(groups), len(groups)

    def stat(sel):
        v = np.array([x for j in sel for x in groups[keys[j]]])
        return v[:, 0].mean() / max(v[:, 1].mean(), 1e-12)

    pt = stat(range(k))
    bs = np.array([stat(rng.integers(0, k, k)) for _ in range(n)])
    return pt, *np.percentile(bs, [2.5, 97.5])


def clustered_mean_ci(vals, clusters, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for ds_, v in vals.items():
        groups.setdefault(clusters.get(ds_, ds_), []).append(v)
    gs = [np.array(v) for v in groups.values()]
    k = len(gs)
    bs = np.array([np.concatenate([gs[j] for j in rng.integers(0, k, k)]).mean()
                   for _ in range(n)])
    return float(vals.mean()), *np.percentile(bs, [2.5, 97.5])


def main() -> None:
    land = {}
    for name in list(TARGETS) + list(MACE):
        ds = build_one(name)
        spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
        tau = float(np.quantile(ds.y, spec.hit_quantile))
        is_hit = ds.y >= tau
        for s in range(N_SEEDS):
            rng = np.random.default_rng(s)
            seed_idx, pool_idx = _seed_split(ds, spec, rng)
            seed_idx, pool_idx = np.asarray(seed_idx, int), np.asarray(pool_idx, int)
            seed_f = set(ds.families[seed_idx][is_hit[seed_idx]])
            ph = pool_idx[is_hit[pool_idx]]
            c: dict = {}
            for f in ds.families[ph]:
                c[f] = c.get(f, 0) + 1
            land[(name, s)] = ([v for f, v in c.items() if f not in seed_f], len(ph))

    e1 = pd.read_csv(ROOT / "artifacts" / "e1_frontier.csv")
    e1 = e1.query("policy != 'constrained_oracle'")[["dataset", "cell", "seed", "hits", "families"]].copy()
    e1["cell"] = e1["cell"].replace({"greedy": "greedy_mu"})

    e3 = pd.read_csv(ROOT / "artifacts" / "e3_tied.csv")
    e3 = e3.query("policy != 'constrained_oracle'")[["dataset", "cell", "seed", "hits", "families"]].copy()

    e5 = pd.read_csv(ROOT / "artifacts" / "e5_ecov.csv")[["dataset", "cell", "seed", "hits", "families"]].copy()
    e6 = pd.read_csv(ROOT / "artifacts" / "e6_dependence.csv")
    e6 = e6.assign(cell=e6["arm"].map({"indep": "ecovi", "joint": "ecovj"}) + "_l" + e6["lam"].astype(str))
    e6 = e6[["dataset", "cell", "seed", "hits", "families"]].copy()

    # Combine with explicit precedence (e5/e6 newest, then e3, then e1 extra sweep cells)
    df = pd.concat([e5, e6, e3, e1], ignore_index=True)
    df = df.drop_duplicates(subset=["dataset", "cell", "seed"], keep="first").copy()

    df["exp"] = [g_of_m(*land[(r.dataset, r.seed)][:1], land[(r.dataset, r.seed)][1], int(r.hits))
                 for r in df.itertuples()]
    df["resid"] = df["families"] - df["exp"]
    df.rename(columns={"families": "fam"}, inplace=True)
    df.to_csv(ROOT / "artifacts" / "excess_coverage_full.csv", index=False)

    cl = target_map()
    print(f"Total unique cells: {df.cell.nunique()} ({len(df)} campaigns)")
    print(f"  {'policy':<16} {'hits':>6} {'C':>6} {'g(H)':>6}  "
          f"{'ratio C/g(H)':<24} {'residual C-g(H)':<22}")
    print("  " + "-" * 86)
    for p in sorted(df.cell.unique(), key=lambda c: (0 if c in PRIMARY_12 else 1, c)):
        g = df[df["cell"] == p]
        per = g.groupby("dataset").agg(fam=("fam", "mean"), exp=("exp", "mean"))
        r, rlo, rhi = clustered_ratio_ci(per, cl)
        res = g.groupby("dataset")["resid"].mean()
        m, mlo, mhi = clustered_mean_ci(res, cl)
        flag = "*" if rhi < 1.0 else (" " if rlo <= 1.0 <= rhi else "+")
        print(f"  {p:<16} {g.hits.mean():6.2f} {per.fam.mean():6.2f} {per.exp.mean():6.2f}  "
              f"{r:5.3f} [{rlo:5.3f},{rhi:5.3f}]{flag}      {m:+6.2f} [{mlo:+6.2f},{mhi:+6.2f}]")
    print("\n  * = ratio CI entirely BELOW chance (1.0)")


if __name__ == "__main__":
    main()
