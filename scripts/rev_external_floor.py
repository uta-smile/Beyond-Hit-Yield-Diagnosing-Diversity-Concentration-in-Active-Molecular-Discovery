"""Attainment floor R_min for the ARCHIVED ActiveDelta benchmark, at realised m.

Table 1 reports an attainment floor for every benchmark row, and Section 7 asks the
whole field to report one (recommendation 3). The GLARE row is produced by
scripts/rev_glare_audit.py and the primary row by scripts/rev_primary_floor.py, but
no script has ever produced the ActiveDelta row: a search of the full git history
shows R_min and C_min appear only in GLARE/C2 files. This closes that gap.

The floor is

    R_min = C_min(max(0, m - H_seed)) / g(m)

with C_min filling the largest unhit active families first. Everything else reuses
scripts/c1_run.py directly, so the pool, the Murcko partition, the hit definition
(top n//10 rows by Y) and the row assignment are byte-identical to the published
reanalysis rather than re-implemented here.

ActiveDelta campaigns start from 2 seed compounds rather than 100, so H_seed is
near zero and the offset gives almost no relief. That is the structural reason the
external floor sits well above the primary benchmark's.

Output
    artifacts/rev/external_floor.csv          per campaign
    artifacts/rev/external_floor_summary.csv  per method, and the Table 1 range
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.c1_run import POOLS, REPS, TAG, _campaign_files  # noqa: E402
from scripts.c1_score import assign_rows, g_of_m  # noqa: E402

REV_DIR = ROOT / "artifacts" / "rev"


def c_min(sizes: list[int], m: int) -> int:
    """Fewest unhit active families that can hold m hits: fill the largest first."""
    if m <= 0:
        return 0
    got = n = 0
    for h in sorted(sizes, reverse=True):
        if got >= m:
            break
        got += h
        n += 1
    return n


BUDGETS = (20, 40, 60, 100, 200)


def floor_for(ds: str, meth: str, rep: str) -> list[dict]:
    """One row per budget slice, truncating acquisitions exactly as c1_early_rounds."""
    d = POOLS.get(ds)
    pool, murcko, hits = d["pool"], d["murcko"], d["hits"]
    tr = _campaign_files(ds, meth, rep)
    if tr is None:
        return []

    idx = assign_rows(pool, tr)
    seed_i = [i for i in idx[:2] if i is not None]
    acq_all = [i for i in idx[2:] if i is not None]

    seed_hit_fams = {murcko[i] for i in seed_i if i in hits}
    avail = hits - set(seed_i)
    n_h = len(avail)
    h_all = Counter(murcko[i] for i in avail)
    hf_new = [c for f, c in h_all.items() if f not in seed_hit_fams]
    h_seed = sum(c for f, c in h_all.items() if f in seed_hit_fams)

    out = []
    for B in BUDGETS:
        acq_i = acq_all[:B]
        m = sum(1 for i in acq_i if i in hits)
        acq_hit_fams = {murcko[i] for i in acq_i if i in hits}
        C = len(acq_hit_fams - seed_hit_fams)
        g = g_of_m(h_all, n_h, m, seed_hit_fams)
        if g <= 0.0:
            continue
        cmn = c_min(hf_new, max(0, m - h_seed))
        out.append({"dataset": ds, "method": meth, "rep": rep, "B": B,
                    "n_h": n_h, "m": m, "C": C, "g": g,
                    "H_seed": h_seed, "n_F_new": len(hf_new),
                    "C_min": cmn, "R_min": cmn / g, "R": C / g,
                    "sat": m / max(n_h, 1)})
    return out


def main() -> None:
    inv = pd.read_csv(ROOT / "artifacts" / "c1_campaign_scores.csv")
    # The paper's external analysis is the 79 protein-disjoint targets, not all 99.
    datasets = sorted(inv.loc[inv["disjoint"], "dataset"].unique())
    print(f"ActiveDelta floor: {len(datasets)} protein-disjoint datasets x "
          f"{len(TAG)} methods x {len(REPS)} reps x {len(BUDGETS)} budgets", flush=True)

    rows = []
    for k, ds in enumerate(datasets, 1):
        for meth in TAG:
            for rep in REPS:
                try:
                    rows.extend(floor_for(ds, meth, rep))
                except Exception as exc:  # noqa: BLE001
                    print(f"  skip {ds}/{meth}/{rep}: {exc}", flush=True)
        if k % 20 == 0:
            print(f"  {k}/{len(datasets)} datasets", flush=True)

    df = pd.DataFrame(rows)
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REV_DIR / "external_floor.csv", index=False)
    print(f"\n{len(df)} campaigns scored across {df.dataset.nunique()} datasets\n")

    viol = int((df.R < df.R_min - 1e-9).sum())
    print(f"bound R >= R_min violations: {viol} of {len(df)}"
          f"{'  <-- FLOOR IS WRONG' if viol else '  (floor is valid)'}\n")

    summ = []
    for (B, meth), sub in df.groupby(["B", "method"]):
        per_ds = sub.groupby("dataset").agg(
            R_min=("R_min", "mean"), R=("R", "mean"),
            m=("m", "mean"), sat=("sat", "mean"))
        summ.append({
            "B": B, "method": meth, "n_datasets": len(per_ds),
            "m_mean": float(per_ds.m.mean()),
            "sat_mean": float(per_ds.sat.mean()),
            "R_mean": float(per_ds.R.mean()),
            "R_min_mean": float(per_ds.R_min.mean()),
            "R_min_p10": float(per_ds.R_min.quantile(0.10)),
            "R_min_p90": float(per_ds.R_min.quantile(0.90)),
        })
    sdf = pd.DataFrame(summ)
    sdf.to_csv(REV_DIR / "external_floor_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(sdf.round(4).to_string(index=False))

    print("\n=== floor and saturation by budget slice (per-dataset, all methods) ===")
    for B, sub in df.groupby("B"):
        fl = sub.groupby("dataset")["R_min"].mean()
        sa = sub.groupby("dataset")["sat"].mean()
        print(f"  B={B:3d}  floor 10-90pct {fl.quantile(.1):.3f}-{fl.quantile(.9):.3f} "
              f"(median {fl.median():.3f})   sat {sa.quantile(.1):.3f}-{sa.quantile(.9):.3f} "
              f"(mean {sa.mean():.3f})")
    allB = df.groupby("dataset")["R_min"].mean()
    print(f"\n  pooled over budgets, 10-90pct: {allB.quantile(.1):.3f} - {allB.quantile(.9):.3f}")
    print("  (Table 1 prints floor 0.25--0.62 and saturation 24--88%)")


if __name__ == "__main__":
    main()
