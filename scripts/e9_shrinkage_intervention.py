"""E9: test the shrinkage mechanism in BOTH directions.

E8 measured a candidate mechanism rather than proposing one: in families with no
revealed compound the GP posterior shrinks toward its prior, compressing those
predictions by 30-55% in SPREAD while leaving their mean slightly HIGH. Because
every policy here selects by an upper tail, unfamiliar chemistry is excluded by
dispersion rather than by rank -- on FXA, 16.3% of the pool and 0.0% of the top
5%.

Association, not causation. Two interventions push on it in opposite directions.

H10 -- SUFFICIENCY. Give the synthetic surrogate the one property it lacked.
     `fidelity_shrink` compresses unfamiliar predictions toward their group mean
     while preserving that mean, so shrinkage is added WITHOUT adding bias.
     E7 showed every calibrated synthetic cell leaves allocation ABOVE chance
     (minimum 1.193 for ecov, 0.958 for greedy). If shrinkage alone drives those
     below chance, it is sufficient to produce the failure.

H11 -- NECESSITY. Reverse it on the real GP:

         a(x) = mean_g + (mu(x) - mean_g) * (s_ref / (s_g + eps))^alpha

     g the familiarity stratum, group MEANS preserved, so only dispersion moves.
     alpha = 0 is untouched mean greedy by construction, which is the null the
     validation below checks.

PRE-REGISTERED BEFORE RUNNING, so the threshold is not chosen to fit:

  H12 acceptable cost. Mean greedy takes 47.40 hits at a conditioned ratio of
      0.270. The correction is PRACTICALLY USEFUL if some alpha raises the
      conditioned ratio to >= 1.0 -- chance -- while costing <= 5 hits, about
      10% of yield. Coverage gained at a larger hit cost is forced exploration,
      not efficiency, and will be reported as such.

  A ratio that rises while RAW families fall is better allocation with worse
  discovery, and is also reported as such rather than as a win.

Shrinkage is not assumed to be a defect. A GP compresses unfamiliar predictions
because it genuinely cannot separate strong from weak compounds there, so
expanding them may amplify noise rather than recover signal. That is precisely
what H12 is for.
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
from trustmol.models.surrogate import tanimoto  # noqa: E402

N_SEEDS = 5
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)       # H11, real GP
SHRINKS = (1.0, 0.75, 0.5, 0.25)           # H10, synthetic at phi=0.5, rho=0
PARTS = ROOT / "artifacts" / "e9_parts"


def one(name: str) -> str:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    rows = []
    for a in ALPHAS:                       # H11: real GP, dispersion corrected
        spec = CampaignSpec(**{**base, "shrink_alpha": a})
        for s in range(N_SEEDS):
            r = run_campaign(ds, "greedy", spec, s)[-1]
            rows.append({"dataset": name, "arm": "realgp", "level": a, "seed": s,
                         "hits": r["hits_found"], "families": r["families_found"]})
    for sh in SHRINKS:                     # H10: synthetic, shrinkage injected
        spec = CampaignSpec(**{**base, "fidelity_phi": 0.5, "fidelity_rho": 0.0,
                               "fidelity_shrink": sh, "tau_hat_mode": "seed"})
        for s in range(N_SEEDS):
            r = run_campaign(ds, "greedy", spec, s)[-1]
            rows.append({"dataset": name, "arm": "synth", "level": sh, "seed": s,
                         "hits": r["hits_found"], "families": r["families_found"]})
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def validate() -> bool:
    """alpha=0 must reproduce plain mean greedy exactly, or nothing is isolated."""
    ds = build_one("CHEMBL4203_Ki")
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__}
    ok = True
    a = run_campaign(ds, "greedy", CampaignSpec(**base), 0)[-1]
    b = run_campaign(ds, "greedy", CampaignSpec(**{**base, "shrink_alpha": 0.0}), 0)[-1]
    same = (a["hits_found"], a["families_found"]) == (b["hits_found"], b["families_found"])
    print(f"  alpha=0 == plain greedy      {a['hits_found']}/{a['families_found']} vs "
          f"{b['hits_found']}/{b['families_found']}  {'PASS' if same else 'FAIL'}")
    ok &= same
    # The first version of this gate tested ONE dataset at ONE seed and failed
    # the sweep, wrongly: the correction can reshape the top 5% while leaving
    # the top 5 -- the batch actually bought -- untouched on a given start.
    # Measured on CHEMBL4203_Ki, equalising dispersion moves the unfamiliar
    # share of the top 5% from 56.7% to 80.0% while the selected batch does not
    # change. The gate now asks whether the campaign outcome moves ANYWHERE
    # across several datasets and seeds, which is what "live" has to mean.
    moved = 0
    for nm in ("CHEMBL4203_Ki", "CHEMBL234_Ki", "FXA"):
        d2 = build_one(nm)
        d2.K = tanimoto(d2.X, d2.X)
        b2 = {**SPEC.__dict__, "temporal_seed": d2.benchmark == "RetroDMTA"}
        for s in range(2):
            p = run_campaign(d2, "greedy", CampaignSpec(**b2), s)[-1]
            q = run_campaign(d2, "greedy",
                             CampaignSpec(**{**b2, "shrink_alpha": 1.0}), s)[-1]
            if (p["hits_found"], p["families_found"]) != (q["hits_found"], q["families_found"]):
                moved += 1
    print(f"  alpha=1 changes outcomes     {moved}/6 (dataset, seed) starts  "
          f"{'PASS' if moved > 0 else 'FAIL (inert everywhere)'}")
    ok &= moved > 0
    d = run_campaign(ds, "greedy", CampaignSpec(
        **{**base, "fidelity_phi": 0.5, "fidelity_shrink": 1.0,
           "tau_hat_mode": "seed"}), 0)[-1]
    e = run_campaign(ds, "greedy", CampaignSpec(
        **{**base, "fidelity_phi": 0.5, "fidelity_shrink": 0.25,
           "tau_hat_mode": "seed"}), 0)[-1]
    moved2 = (d["hits_found"], d["families_found"]) != (e["hits_found"], e["families_found"])
    print(f"  synthetic shrink is live     {d['hits_found']}/{d['families_found']} vs "
          f"{e['hits_found']}/{e['families_found']}  {'PASS' if moved2 else 'FAIL (inert)'}")
    return ok and moved2


def main() -> None:
    print("VALIDATION (before any sweep):")
    if not validate():
        print("\n  CONTROLS FAILED -- not sweeping.")
        return
    print("  controls pass\n")

    PARTS.mkdir(parents=True, exist_ok=True)
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    print(f"E9: {len(ALPHAS)} alphas + {len(SHRINKS)} shrink levels x "
          f"{len(names)} datasets x {N_SEEDS} seeds, {w} workers "
          f"({len(todo)} to run)", flush=True)
    t0 = time.time()
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed({ex.submit(one, n): n for n in todo}):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    df.to_csv(ROOT / "artifacts" / "e9_shrinkage.csv", index=False)
    print(f"\n{len(names)} datasets in {time.time() - t0:.0f}s")
    print(df.groupby(["arm", "level"])[["hits", "families"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
