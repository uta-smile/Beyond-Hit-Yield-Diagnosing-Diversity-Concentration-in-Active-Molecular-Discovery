"""E10: does correcting mean displacement AND dispersion reach chance?

E9 established that familiarity-dependent shrinkage is SUFFICIENT to cause the
concentration (injecting it drove a calibrated synthetic surrogate from 0.969 to
0.537) and that correcting dispersion alone on the real GP is free but closes
only ~14% of the deficit: 0.270 -> 0.375 for -0.41 hits.

E9's own decomposition said why. Two properties exclude unfamiliar chemistry
from the upper tail, and alpha addresses one:

    CHEMBL234_Ki   raw 4.0%   disp-eq 21.6%   mean-eq 25.0%   both 52.8%
    FXA            raw 0.0%   disp-eq  0.0%   mean-eq  0.0%   both 22.7%

The two-parameter score is

    a(x) = m_g + beta*(m_ref - m_g) + (mu(x) - m_g)*(s_ref/(s_g+eps))^alpha

alpha = beta = 0 is mean greedy exactly, which the validation gate checks.

THE HONEST FRAMING OF BETA. E8 measured the GP as ALREADY overpredicting
unfamiliar compounds, +0.255 against -0.041 for familiar. Raising their mean
further makes potency prediction LESS accurate. beta is therefore an ACQUISITION
correction -- a deliberate change of selection preference -- and not a predictive
one. With two strata it is close to a flat novelty bonus, so `novelty` runs as an
explicit control: if the two-parameter score cannot beat `mu + b*1[unfamiliar]`,
it is ordinary exploration in heavier notation and will be reported as such.

PRE-REGISTERED. H12 is carried over UNCHANGED from E9, set before any of this ran:

  H12  practical sufficiency: conditioned ratio >= 1.0 with hits >= -5.
  H13  mean displacement contributes: beta-only beats alpha=beta=0.
  H14  joint adds value: the best (alpha, beta) beats both single corrections.
  H16  mechanistic value: the best (alpha, beta) beats the best novelty bonus
       at MATCHED hit cost. Beating it while spending more hits is not evidence.

SELECTION BIAS. 25 cells on one benchmark invites picking the best and calling it
a result. Datasets are split by PROTEIN -- alternate clusters, so no protein
appears on both sides -- into dev and held-out. Parameters are chosen on dev
only, and the held-out number is the one that counts.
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

import pandas as pd  # noqa: E402

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, run_campaign  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402
from trustmol.models.surrogate import tanimoto  # noqa: E402

N_SEEDS = 5
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
NOVELTY = (0.0, 0.1, 0.25, 0.5, 1.0)
PARTS = ROOT / "artifacts" / "e10_parts"


def split_by_protein() -> dict[str, str]:
    """Alternate PROTEIN clusters into dev / held-out, so neither shares a target."""
    tmap = target_map()
    names = list(TARGETS) + list(MACE)
    genes = sorted({tmap.get(n, n) for n in names})
    side = {g: ("dev" if i % 2 == 0 else "test") for i, g in enumerate(genes)}
    return {n: side[tmap.get(n, n)] for n in names}


def one(name: str) -> str:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    rows = []
    for a in GRID:
        for b in GRID:
            spec = CampaignSpec(**{**base, "shrink_alpha": a, "shrink_beta": b})
            for s in range(N_SEEDS):
                r = run_campaign(ds, "greedy", spec, s)[-1]
                rows.append({"dataset": name, "arm": "joint", "alpha": a,
                             "beta": b, "level": 0.0, "seed": s,
                             "hits": r["hits_found"],
                             "families": r["families_found"]})
    for b in NOVELTY:
        if b == 0.0:
            continue
        spec = CampaignSpec(**{**base, "novelty_bonus": b})
        for s in range(N_SEEDS):
            r = run_campaign(ds, "greedy", spec, s)[-1]
            rows.append({"dataset": name, "arm": "novelty", "alpha": 0.0,
                         "beta": 0.0, "level": b, "seed": s,
                         "hits": r["hits_found"],
                         "families": r["families_found"]})
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def validate() -> bool:
    base = {**SPEC.__dict__}
    ok = True
    ds = build_one("CHEMBL4203_Ki")
    ds.K = tanimoto(ds.X, ds.X)
    a = run_campaign(ds, "greedy", CampaignSpec(**base), 0)[-1]
    z = run_campaign(ds, "greedy",
                     CampaignSpec(**{**base, "shrink_alpha": 0.0,
                                     "shrink_beta": 0.0}), 0)[-1]
    same = (a["hits_found"], a["families_found"]) == (z["hits_found"], z["families_found"])
    print(f"  alpha=beta=0 == mean greedy   {'PASS' if same else 'FAIL'}")
    ok &= same
    # As in E9, a gate on one start is too narrow: a correction can reshape the
    # upper tail while leaving the five compounds actually bought unchanged.
    for label, kw in (("beta=1 live", {"shrink_beta": 1.0}),
                      ("novelty live", {"novelty_bonus": 0.5})):
        moved = 0
        for nm in ("CHEMBL4203_Ki", "CHEMBL234_Ki", "FXA"):
            d2 = build_one(nm)
            d2.K = tanimoto(d2.X, d2.X)
            b2 = {**SPEC.__dict__, "temporal_seed": d2.benchmark == "RetroDMTA"}
            for s in range(2):
                p = run_campaign(d2, "greedy", CampaignSpec(**b2), s)[-1]
                q = run_campaign(d2, "greedy", CampaignSpec(**{**b2, **kw}), s)[-1]
                if (p["hits_found"], p["families_found"]) != (q["hits_found"], q["families_found"]):
                    moved += 1
        print(f"  {label:<28} {moved}/6 starts move  "
              f"{'PASS' if moved else 'FAIL'}")
        ok &= moved > 0
    return ok


def main() -> None:
    print("VALIDATION:")
    if not validate():
        print("\n  CONTROLS FAILED -- not sweeping.")
        return
    print("  controls pass\n")

    PARTS.mkdir(parents=True, exist_ok=True)
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    print(f"E10: {len(GRID)**2} joint cells + {len(NOVELTY) - 1} novelty levels "
          f"x {len(names)} datasets x {N_SEEDS} seeds, {w} workers "
          f"({len(todo)} to run)", flush=True)
    t0 = time.time()
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed({ex.submit(one, n): n for n in todo}):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    df["split"] = df["dataset"].map(split_by_protein())
    df.to_csv(ROOT / "artifacts" / "e10_joint.csv", index=False)
    print(f"\n{len(names)} datasets in {time.time() - t0:.0f}s")
    print(f"  dev datasets {df[df.split == 'dev'].dataset.nunique()}, "
          f"held-out {df[df.split == 'test'].dataset.nunique()}")
    j = df[df.arm == "joint"]
    print("\n  raw families by (alpha, beta), all datasets:")
    print("  " + pd.pivot_table(j, index="alpha", columns="beta",
                                values="families").round(2).to_string())


if __name__ == "__main__":
    main()
