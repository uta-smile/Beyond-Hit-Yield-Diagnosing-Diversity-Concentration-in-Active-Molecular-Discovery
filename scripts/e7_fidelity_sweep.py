"""E7: does error MAGNITUDE or error STRUCTURE drive chemical concentration?

The diagnostic experiment the previous twelve were a foundation for. Everything
measured so far CHARACTERISES the failure -- every policy spreads its hits across
fewer families than conditional chance, and correcting the acquisition objective
closes only ~9% of the random-to-oracle gap -- without identifying its cause.

THE KNOBS. The GP's marginals are replaced by a synthetic surrogate

    mu_i = y_i + phi*s_y*( sqrt(rho)*z_f(i) + sqrt(1-rho)*eps_i ),  var = (phi*s_y)^2

with z_f one draw shared across family f and eps_i per compound, both standard
normal. Var(mu - y) = (phi*s_y)^2 for EVERY rho, so:

    phi  controls how WRONG the surrogate is
    rho  controls whether it is wrong about whole FAMILIES at once

Verified: realised error sd stays ~1.0 across rho while within-family error
correlation tracks rho (0.04, 0.20, 0.43, 0.78, 1.00).

Predictions are calibrated by construction at every setting, so nothing here can
be confounded with miscalibration. This uses hidden labels: a diagnostic
intervention, never a deployable result, and every number is an upper bound on
what a real surrogate could supply.

rho is NOT the posterior covariance tested in E6. That was the model's ESTIMATE
of predictive dependence; this is how the model is actually WRONG. A surrogate
can estimate dependence badly while having strongly correlated errors.

MATCHING. The noise generator is keyed to (seed, round) and not to the policy,
so every arm at a given cell sees the same realisation and comparisons are paired.

PRE-REGISTERED, before the run:
  H1a  hits rise monotonically as phi falls, at every rho.
  H1b  the hit-CONDITIONED coverage ratio -- allocation net of yield -- rises,
       falls, or turns over as phi falls. H5 fixes ecov's perfect-information
       endpoint at >= 1.0 and the measured real-GP endpoint is 0.52, so the
       curve cannot be flat throughout.
  H6   at fixed phi, raising rho REDUCES conditioned coverage. If so, correlated
       error concentrates discovery and error structure matters independently of
       error size.
  H7   some (phi, rho) reproduces the real GP's behaviour -- 34.8 hits at 3.50
       families in the pilot. If correlated error can reproduce it, the
       structured-error mechanism is supported; if no cell can, the GP is wrong
       in some further way (systematic bias, cross-family generalisation) and
       the explanation is incomplete.
  H3   greedy_mu, which has no coverage term, should not track ecov.

A NOTE ON WHAT H3 CAN SHOW: greedy plateauing below ecov demonstrates that the
acquisition objective matters under high fidelity. It does not establish general
acquisition inefficiency, and is not reported as such.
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
from tqdm import tqdm  # noqa: E402

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split, run_campaign  # noqa: E402
from trustmol.models.surrogate import tanimoto  # noqa: E402

#: phi = 0 EXACTLY is excluded. The pilot showed why: at zero variance every
#: candidate's p_hit underflows to exactly 0.0 (measured: 100%), scores tie, and
#: argmax returns index 0 -- perfect information produced ecov's WORST result,
#: 37.8 hits against 73.0 at phi=0.125. The endpoint is approached by limit.
PHIS: tuple[float, ...] = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
RHOS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

ARMS = (("ecov", "ecov_l4"), ("greedy", "greedy_mu"), ("greedy_tied", "pgreedy"))


def run_one(name: str) -> str:
    parts = ROOT / "artifacts" / os.environ.get("E7_PARTS", "e7_parts")
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    n_seeds = int(os.environ.get("E7_SEEDS", 5))
    rows = []

    # Threshold error: the seed estimate is unbiased in expectation but is a
    # finite-sample quantile, so record how far it actually lands from tau.
    # Perfect potency predictions with a wrong threshold are not perfect hit
    # information, and this is what says by how much.
    spec0 = CampaignSpec(**base)
    tau = float(np.quantile(ds.y, spec0.hit_quantile))
    for s in range(n_seeds):
        si, _ = _seed_split(ds, spec0, np.random.default_rng(s))
        th = float(np.quantile(ds.y[np.asarray(si, int)], spec0.hit_quantile))
        rows.append({"dataset": name, "policy": "_threshold", "phi": np.nan,
                     "rho": np.nan, "real_gp": False, "seed": s,
                     "hits": np.nan, "families": np.nan,
                     "tau": tau, "tau_hat": th, "tau_err": th - tau})

    cells: list[tuple[float | None, float]] = [(None, 0.0)]
    cells += [(p, r) for p in PHIS for r in RHOS]
    for phi, rho in cells:
        for pol, tag in ARMS:
            kw = {**base, "fidelity_phi": phi, "fidelity_rho": rho,
                  "tau_hat_mode": "seed"}
            if pol == "ecov":
                kw["ecov_lambda"] = 4.0
            if pol == "greedy_tied":
                kw["tied_eps"] = 0.0
            spec = CampaignSpec(**kw)
            for s in range(n_seeds):
                res = run_campaign(ds, pol, spec, s)[-1]
                rows.append({"dataset": name, "policy": tag,
                             "phi": np.nan if phi is None else phi,
                             "rho": np.nan if phi is None else rho,
                             "real_gp": phi is None, "seed": s,
                             "hits": res["hits_found"],
                             "families": res["families_found"],
                             "tau": np.nan, "tau_hat": np.nan, "tau_err": np.nan})
    parts.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parts / f"{name}.csv", index=False)
    return name


def main() -> None:
    names = list(TARGETS) + list(MACE)
    parts = ROOT / "artifacts" / os.environ.get("E7_PARTS", "e7_parts")
    parts.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (parts / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    n_cells = 1 + len(PHIS) * len(RHOS)
    print(f"E7 FULL: {n_cells} cells x {len(ARMS)} arms x {len(names)} datasets "
          f"x {os.environ.get('E7_SEEDS', 5)} seeds, {w} workers "
          f"({len(todo)} datasets to run)", flush=True)

    t0 = time.time()
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in tqdm(cf.as_completed({ex.submit(run_one, n): n for n in todo}),
                          total=len(todo), desc="datasets"):
                f.result()

    df = pd.concat([pd.read_csv(parts / f"{n}.csv") for n in names],
                   ignore_index=True)
    out = ROOT / "artifacts" / os.environ.get("E7_OUT", "e7_fidelity.csv")
    df.to_csv(out, index=False)
    print(f"\n{len(names)} datasets in {time.time() - t0:.0f}s -> {out.name}")

    th = df[df.policy == "_threshold"]
    print(f"\n  seed threshold error: mean {th.tau_err.mean():+.3f}, "
          f"sd {th.tau_err.std():.3f}, "
          f"|err| p90 {th.tau_err.abs().quantile(0.9):.3f}  (potency units)")

    e = df[(df.policy == "ecov_l4") & ~df.real_gp]
    print("\n  ecov raw families by (phi, rho):")
    print("  " + pd.pivot_table(e, index="phi", columns="rho",
                                values="families").round(2).to_string())
    g = df[(df.policy == "ecov_l4") & df.real_gp]
    print(f"\n  real GP reference: {g.hits.mean():.1f} hits, "
          f"{g.families.mean():.2f} families")


if __name__ == "__main__":
    main()
