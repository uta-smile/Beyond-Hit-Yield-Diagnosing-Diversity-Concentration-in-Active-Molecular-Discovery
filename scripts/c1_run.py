"""C1 execution — score the 1,782 archived ActiveDelta campaigns.

Implements artifacts/c1/preregistration.md exactly. Refuses to start unless
artifacts/c1/SIGNED_OFF exists, and records the frozen hash it was run against.

Pass 1 scores every campaign under the primary definition and the three
sensitivities that share the pool (S3 acyclic, S5 their raw convention, S7 all
seed scaffolds). S2 (deduplicated pool) and S6 (Butina families) need a
different pool or family map and get their own passes. S1 and S4 are filters
over the primary scores, not rescorings.

No model is trained. No parameter is tuned.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from scripts.c1_independence_audit import fetch  # noqa: E402
from scripts.c1_score import assign_rows, g_of_m, hit_rows, score  # noqa: E402

RDLogger.DisableLog("rdApp.*")

SIGNOFF = ROOT / "artifacts" / "c1" / "SIGNED_OFF"
TAG = {"ADCP": "DeepDelta5", "ADXGB": "Delta_XGBoost", "CP": "ChemProp50",
       "XGB": "XGBoost", "RF": "RandomForest", "Random": "Random_Selection"}
REPS = ("R1", "R2", "R3")
BOOT = 6000
RNG = np.random.default_rng(20261125)


# ----------------------------------------------------------------- pool cache
class Pools:
    def __init__(self) -> None:
        self._c: dict[str, dict] = {}

    def get(self, ds: str) -> dict:
        if ds in self._c:
            return self._c[ds]
        pool = fetch(f"Datasets/Train/{ds}_train.csv").reset_index(drop=True)
        mols = [Chem.MolFromSmiles(s) for s in pool.SMILES]
        murcko = [Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) if m else None
                  for m in mols]
        d = dict(pool=pool, murcko=murcko, hits=hit_rows(pool))
        self._c[ds] = d
        return d

    def butina(self, ds: str) -> list[str]:
        d = self.get(ds)
        if "butina" not in d:
            from trustmol.chem.families import butina_families
            d["butina"] = butina_families(list(d["pool"].SMILES), cutoff=0.4)
        return d["butina"]

    def dedup(self, ds: str) -> dict:
        d = self.get(ds)
        if "dedup" in d:
            return d["dedup"]
        p = d["pool"].copy()
        p["canon"] = [Chem.MolToSmiles(m) if m else None
                      for m in (Chem.MolFromSmiles(s) for s in p.SMILES)]
        g = (p.dropna(subset=["canon"]).groupby("canon", sort=False)
             .agg(Y=("Y", "median")).reset_index())
        g = g.rename(columns={"canon": "SMILES"}).reset_index(drop=True)
        mols = [Chem.MolFromSmiles(s) for s in g.SMILES]
        d["dedup"] = dict(
            pool=g,
            murcko=[Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) if m else None
                    for m in mols],
            hits=hit_rows(g),
            canon_of_row=dict(zip(p.index, p["canon"])),
            row_of_canon={c: i for i, c in enumerate(g.SMILES)},
        )
        return d["dedup"]


POOLS = Pools()


def _campaign_files(ds: str, meth: str, rep: str):
    base = (f"Results/Exploitative_Active_Learning_Results/"
            f"AL_Exploitative_{meth}_{rep}/{ds}")
    tr = fetch(f"{base}_train_round_{TAG[meth]}_200_{rep}.csv")
    return tr.reset_index(drop=True) if tr is not None else None


def score_primary(ds: str, meth: str, rep: str) -> dict | None:
    """Primary, plus S3 / S5 / S7, which share the pool."""
    d = POOLS.get(ds)
    pool, murcko, hits = d["pool"], d["murcko"], d["hits"]
    tr = _campaign_files(ds, meth, rep)
    if tr is None:
        return None

    idx = assign_rows(pool, tr)                 # seeds AND buys, one bucket state
    unmapped = sum(i is None for i in idx)
    seed_i = [i for i in idx[:2] if i is not None]
    acq_i = [i for i in idx[2:] if i is not None]

    seed_hit_fams = {murcko[i] for i in seed_i if i in hits}
    all_seed_fams = {murcko[i] for i in seed_i}            # S7
    avail = hits - set(seed_i)
    n_h = len(avail)
    h_all = Counter(murcko[i] for i in avail)
    acq_hit_fams = {murcko[i] for i in acq_i if i in hits}
    m = sum(1 for i in acq_i if i in hits)

    out = dict(dataset=ds, method=meth, rep=rep, unmapped=unmapped,
               n_pool=len(pool), n_acq=len(acq_i), n_hit_pool=len(hits))

    # ---- primary
    s = score(h_all, n_h, m, seed_hit_fams, len(acq_hit_fams - seed_hit_fams))
    out |= {f"{k}": v for k, v in s.items()}

    # ---- S3: acyclic kept as possible hits, contributing no family
    h3 = {f: c for f, c in h_all.items() if f != ""}
    c3 = len({f for f in acq_hit_fams if f != ""} - seed_hit_fams)
    g3 = g_of_m(h3, n_h, m, seed_hit_fams)
    out |= dict(s3_C=c3, s3_g=g3, s3_A=c3 - g3,
                s3_R=(c3 / g3) if g3 > 0 else None)

    # ---- S5: their raw convention -- all acquired compounds, seeds included
    out["s5_raw_scaffolds"] = len({murcko[i] for i in seed_i + acq_i})
    out["s5_raw_scaffolds_nonseed"] = len({murcko[i] for i in acq_i})

    # ---- S7: F_seed = scaffolds of ALL seed compounds
    c7 = len(acq_hit_fams - all_seed_fams)
    g7 = g_of_m(h_all, n_h, m, all_seed_fams)
    out |= dict(s7_C=c7, s7_g=g7, s7_A=c7 - g7,
                s7_R=(c7 / g7) if g7 > 0 else None)
    return out


def score_family_variant(ds: str, meth: str, rep: str, fams: list[str],
                         prefix: str) -> dict | None:
    """Same pool and hit set, a different family map (S6)."""
    d = POOLS.get(ds)
    pool, hits = d["pool"], d["hits"]
    tr = _campaign_files(ds, meth, rep)
    if tr is None:
        return None
    idx = assign_rows(pool, tr)
    seed_i = [i for i in idx[:2] if i is not None]
    acq_i = [i for i in idx[2:] if i is not None]
    sf = {fams[i] for i in seed_i if i in hits}
    avail = hits - set(seed_i)
    n_h = len(avail)
    h = Counter(fams[i] for i in avail)
    m = sum(1 for i in acq_i if i in hits)
    c = len({fams[i] for i in acq_i if i in hits} - sf)
    s = score(h, n_h, m, sf, c)
    return dict(dataset=ds, method=meth, rep=rep,
                **{f"{prefix}_{k}": v for k, v in s.items()})


def score_dedup(ds: str, meth: str, rep: str) -> dict | None:
    """S2: collapse by canonical SMILES (median Y), recompute hits."""
    d = POOLS.get(ds)
    dd = POOLS.dedup(ds)
    tr = _campaign_files(ds, meth, rep)
    if tr is None:
        return None
    idx = assign_rows(d["pool"], tr)
    seed_rows = [i for i in idx[:2] if i is not None]
    acq_rows = [i for i in idx[2:] if i is not None]
    c_of = dd["canon_of_row"]
    r_of = dd["row_of_canon"]
    # a structure in both halves is assigned to ACQUIRED; seeds claim first
    seed_c = {r_of[c_of[i]] for i in seed_rows if c_of.get(i) in r_of}
    acq_c = {r_of[c_of[i]] for i in acq_rows if c_of.get(i) in r_of} - seed_c
    mk, hits = dd["murcko"], dd["hits"]
    sf = {mk[i] for i in seed_c if i in hits}
    avail = hits - seed_c
    n_h = len(avail)
    h = Counter(mk[i] for i in avail)
    m = len(acq_c & hits)
    c = len({mk[i] for i in acq_c if i in hits} - sf)
    s = score(h, n_h, m, sf, c)
    return dict(dataset=ds, method=meth, rep=rep,
                **{f"s2_{k}": v for k, v in s.items()})


# ------------------------------------------------------------------ inference
def dataset_ratio(g: pd.DataFrame, cc: str, gc: str) -> float | None:
    """R_d = sum_r C / sum_r g(m), over eligible replicates."""
    den = g[gc].sum()
    return (g[cc].sum() / den) if den > 0 else None


def cluster_boot(vals: dict[str, float], clus: dict[str, str],
                 n: int = BOOT) -> tuple[float, float, float, np.ndarray]:
    """Resample CLUSTERS with replacement; statistic = unweighted dataset mean."""
    by: dict[str, list[float]] = {}
    for ds, v in vals.items():
        by.setdefault(clus[ds], []).append(v)
    keys = list(by)
    point = float(np.mean([v for vs in by.values() for v in vs]))
    draws = np.empty(n)
    for b in range(n):
        pick = RNG.integers(0, len(keys), len(keys))
        vs = [v for j in pick for v in by[keys[j]]]
        draws[b] = np.mean(vs)
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), draws


def boot_p(draws: np.ndarray, null: float) -> float:
    lo = float((draws <= null).mean())
    hi = float((draws >= null).mean())
    return float(min(1.0, 2 * min(lo, hi)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (len(items) - i) * p)
        prev = max(prev, adj)
        out[k] = prev
    return out


# ----------------------------------------------------------------- orchestration
def datasets_and_clusters():
    txt = (ROOT / "data" / "raw" / "activedelta" / "_scaffold_analysis.py").read_text()
    allds = [m for ln in txt.splitlines() if "'CHEMBL" in ln
             for m in re.findall(r"CHEMBL[0-9]+-[0-9]+", ln)]
    inv = pd.read_csv(ROOT / "artifacts" / "dataset_inventory.csv")
    ours = {d.split("_")[0] for d in inv.dataset if d.startswith("CHEMBL")}
    disjoint = [d for d in allds if d.split("-")[0] not in ours]

    tid = pd.read_csv(ROOT / "artifacts" / "c1_target_identity.csv")
    # clusters are PROTEIN identity: orthologs under one pref_name merge
    name_of = dict(zip(tid.tid, tid.name))
    clus = {d: str(name_of.get(d.split("-")[0], d.split("-")[0])) for d in allds}

    ov = pd.read_csv(ROOT / "artifacts" / "c1_compound_overlap.csv")
    low_overlap = set(ov[ov.pct <= 20].dataset)
    return allds, disjoint, clus, low_overlap


TWO_SEED = {"CHEMBL1293269-1", "CHEMBL1908389-1", "CHEMBL2035-1", "CHEMBL2056-1"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="primary pass only")
    a = ap.parse_args()

    if not SIGNOFF.exists():
        print("REFUSED: artifacts/c1/SIGNED_OFF is absent.")
        sys.exit(3)
    print(SIGNOFF.read_text().strip())
    print()

    allds, disjoint, clus, low_ov = datasets_and_clusters()
    print(f"C1 execution -- {len(allds)} datasets, {len(disjoint)} target-disjoint, "
          f"{len(set(clus[d] for d in disjoint))} protein clusters\n")

    rows, rows2, rows6 = [], [], []
    for n, ds in enumerate(allds, 1):
        for meth in TAG:
            for rep in REPS:
                r = score_primary(ds, meth, rep)
                if r:
                    rows.append(r)
                if not a.quick:
                    r2 = score_dedup(ds, meth, rep)
                    if r2:
                        rows2.append(r2)
        if not a.quick:
            fams = POOLS.butina(ds)
            for meth in TAG:
                for rep in REPS:
                    r6 = score_family_variant(ds, meth, rep, fams, "s6")
                    if r6:
                        rows6.append(r6)
        POOLS._c.pop(ds, None)                       # keep memory bounded
        if n % 10 == 0:
            print(f"  scored {n}/{len(allds)} datasets", flush=True)

    d = pd.DataFrame(rows)
    if rows2:
        d = d.merge(pd.DataFrame(rows2), on=["dataset", "method", "rep"], how="left")
    if rows6:
        d = d.merge(pd.DataFrame(rows6), on=["dataset", "method", "rep"], how="left")
    d["disjoint"] = ~d.dataset.isin(set(allds) - set(disjoint))
    d["low_overlap"] = d.dataset.isin(low_ov)
    d["two_seed"] = d.dataset.isin(TWO_SEED)
    d.to_csv(ROOT / "artifacts" / "c1_campaign_scores.csv", index=False)
    print(f"\n  scored {len(d)} campaigns -> artifacts/c1_campaign_scores.csv")
    print(f"  unmapped acquired rows: {int(d.unmapped.sum())}")
    print(f"  campaign status: {dict(d.status.value_counts())}")


if __name__ == "__main__":
    main()
