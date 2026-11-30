"""Attainment floor R_min for the PRIMARY benchmark, at each campaign's realised m.

Section 2.3 defines the attainable floor

    R_min(m) = C_min(m') / g(m),      m' = max(0, m - H_seed)

where C_min fills the largest unhit active families first, and reports it as a
reporting requirement for the whole field (recommendation 3). The manuscript
applies it to GLARE and to the ActiveDelta archive, but Table 1's primary-benchmark
floor column is not produced by any script in the repository, and the headline
R = 0.258 for Mean greedy is never set beside its own floor.

This script closes both gaps. For every dataset and seed it reconstructs the exact
seed split used by the campaigns, derives F_new, h_f, N_H and H_seed, and evaluates
R_min at the realised hit count m of each policy, together with the realised R.

No surrogate is fitted: the floor is pure combinatorics over the stored pool
structure, so this is cheap and exactly reproducible.

Outputs
    artifacts/rev/primary_floor.csv          per dataset x seed x policy
    artifacts/rev/primary_floor_summary.csv  per policy summary
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.excess_coverage_full import g_of_m  # noqa: E402
from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split  # noqa: E402

N_SEEDS = 5
REV_DIR = ROOT / "artifacts" / "rev"
POLICIES = ("greedy", "random", "thompson", "ucb", "qpo", "lookahead", "oracle")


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


def structure_for(ds, seed: int) -> dict:
    """Pool structure a campaign faces: F_new sizes, N_H, H_seed."""
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau
    si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
    si, pi = np.asarray(si, int), np.asarray(pi, int)

    seed_hit_fams = set(ds.families[si][is_hit[si]])      # F_seed
    pool_fams = ds.families[pi]
    pool_hit = is_hit[pi]

    n_hits = int(pool_hit.sum())                           # N_H: all pool hits
    hf_new: dict = {}
    h_seed = 0
    for f, h in zip(pool_fams[pool_hit], np.ones(n_hits, int)):
        if f in seed_hit_fams:
            h_seed += int(h)
        else:
            hf_new[f] = hf_new.get(f, 0) + int(h)
    return {"n_hits": n_hits, "hf_new": list(hf_new.values()), "h_seed": h_seed}


def main() -> None:
    camp = pd.read_csv(ROOT / "artifacts" / "phase1_campaigns.csv")
    final = camp.sort_values("budget_spent").groupby(
        ["dataset", "policy", "seed"], as_index=False).last()

    names = list(TARGETS) + list(MACE)
    rows = []
    for name in names:
        ds = build_one(name)
        for s in range(N_SEEDS):
            st = structure_for(ds, s)
            if not st["hf_new"]:
                continue
            for pol in POLICIES:
                sel = final[(final.dataset == name) & (final.policy == pol)
                            & (final.seed == s)]
                if sel.empty:
                    continue
                m = int(sel.iloc[0]["hits_found"])
                C = int(sel.iloc[0]["families_found"])
                g = g_of_m(st["hf_new"], st["n_hits"], m)
                if g <= 0:
                    continue
                m_eff = max(0, m - st["h_seed"])
                cmn = c_min(st["hf_new"], m_eff)        # Eq. 4 with the H_seed offset
                cmn_ns = c_min(st["hf_new"], m)         # variant: no offset
                rows.append({
                    "dataset": name, "seed": s, "policy": pol,
                    "m": m, "C": C, "g": g,
                    "N_H": st["n_hits"], "H_seed": st["h_seed"],
                    "n_F_new": len(st["hf_new"]),
                    "C_min": cmn, "R_min": cmn / g, "R": C / g,
                    "C_min_noshift": cmn_ns, "R_min_noshift": cmn_ns / g,
                })
    df = pd.DataFrame(rows)
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REV_DIR / "primary_floor.csv", index=False)

    print(f"{len(df)} campaign records across {df.dataset.nunique()} datasets\n")

    # Per-dataset floor at the realised m of each policy, then the range across datasets
    summ = []
    for pol, sub in df.groupby("policy"):
        per_ds = sub.groupby("dataset").agg(
            R_min=("R_min", "mean"), R=("R", "mean"), m=("m", "mean"))
        above = int((per_ds.R > per_ds.R_min).sum())
        summ.append({
            "policy": pol, "n_datasets": len(per_ds),
            "m_mean": float(per_ds.m.mean()),
            "R_mean": float(per_ds.R.mean()),
            "R_min_mean": float(per_ds.R_min.mean()),
            "R_min_p10": float(per_ds.R_min.quantile(0.10)),
            "R_min_p90": float(per_ds.R_min.quantile(0.90)),
            "R_min_min": float(per_ds.R_min.min()),
            "R_min_max": float(per_ds.R_min.max()),
            "n_R_above_floor": above,
            "frac_R_above_floor": above / max(len(per_ds), 1),
            # floor-normalised allocation (R - R_min) / (1 - R_min)
            "R_norm_mean": float(((per_ds.R - per_ds.R_min)
                                  / (1.0 - per_ds.R_min).clip(lower=1e-9)).mean()),
        })
    sdf = pd.DataFrame(summ).sort_values("R_mean")
    sdf.to_csv(REV_DIR / "primary_floor_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(sdf.round(4).to_string(index=False))

    gm = df[df.policy == "greedy"].groupby("dataset").agg(
        R_min=("R_min", "mean"), R_min_ns=("R_min_noshift", "mean"), R=("R", "mean"))
    print("\n=== Mean greedy: per-dataset floor spread ===")
    for lbl, col in (("Eq. 4 (with H_seed offset)", "R_min"),
                     ("variant (no offset)", "R_min_ns")):
        v = gm[col]
        print(f"  {lbl:28s} 10-90 pct {v.quantile(0.10):.3f}-{v.quantile(0.90):.3f} | "
              f"full {v.min():.3f}-{v.max():.3f} | median {v.median():.3f}")
    print(f"  datasets with R > R_min (Eq. 4) : {(gm.R > gm.R_min).sum()} of {len(gm)}")
    print(f"  mean R {gm.R.mean():.3f} vs mean floor {gm.R_min.mean():.3f}")
    print("\n  (Table 1 prints the primary-benchmark floor as 0.14-0.39)")

    print("\n=== floor range pooled over ALL policies (as Table 1 may intend) ===")
    for col in ("R_min", "R_min_noshift"):
        per_pol = df.groupby("policy")[col].mean()
        print(f"  {col:15s} across policies: {per_pol.min():.3f} - {per_pol.max():.3f}")
        per_ds = df.groupby("dataset")[col].mean()
        print(f"  {'':15s} across datasets: {per_ds.min():.3f} - {per_ds.max():.3f} "
              f"(10-90 pct {per_ds.quantile(0.1):.3f}-{per_ds.quantile(0.9):.3f})")


if __name__ == "__main__":
    main()
