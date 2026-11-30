"""E13: does a different REPRESENTATION fix the unfamiliar-ranking deficit?

E12 located the bottleneck. Unfamiliar chemistry shows no demonstrated deficit in
true hit prevalence (0.930 [0.710, 1.174]) while the model's precision@5 inside
it is roughly half (0.547 [0.425, 0.688]), and the policy extracts 27% of the
unfamiliar hits available against 47% overall. The constraint is ranking, not
chemistry.

Every previous attempt changed how predictions were USED. This changes the
predictions' INPUT, holding everything else fixed: same kernel-GP model class,
same policy, same seeds, same budget, same families, same metrics. Only the
representation and its matching kernel change, so a difference cannot be
confounded with model architecture.

    fp        Morgan fingerprints + Tanimoto     the existing reference
    desc      RDKit physicochemical descriptors + RBF on standardised features
    jepa      Mol-JEPA 512-d embeddings + cosine  a learned chemical representation
    fp_jepa   average of the fp and jepa kernels  complementary information

THE OUTCOME THAT MATTERS IS NOT GLOBAL ACCURACY. A representation can lift
overall AUROC while leaving unfamiliar ranking exactly as bad, and that would
NOT address the bottleneck. The primary measures are therefore:

    prec_u        precision@5 inside UNFAMILIAR chemistry   (E12's bottleneck)
    prec_ratio    prec_u / prec_f                           (the deficit itself)
    tail_vs_pool  unfamiliar share of the top 5%, / pool share
    extract_unf   fraction of AVAILABLE unfamiliar hits taken
    families      hit-conditioned coverage, and raw
    hits          yield, so a coverage gain bought with yield is visible

PRE-REGISTERED:
  H23  a representation that raises GLOBAL auroc but not prec_ratio has not
       addressed the bottleneck, and is reported as such however good its hits.
  H24  if some representation raises prec_ratio AND tail_vs_pool AND coverage at
       equal hits, the deficit is representational and fixable.
  H25  if NO representation moves prec_ratio, the deficit is not about these
       features, and the next question is about data rather than inputs.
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
from trustmol.models.surrogate import TanimotoGP, cosine, rbf, tanimoto  # noqa: E402

N_SEEDS = 5
PARTS = ROOT / "artifacts" / "e13_parts"
SMILES_DIR = ROOT / "data" / "processed" / "smiles"
EMB_DIR = ROOT / "data" / "processed" / "embeddings" / "moljepa"
DESC_DIR = ROOT / "data" / "processed" / "descriptors"


def auroc(score, label):
    pos = label.astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def descriptors(name: str, n_expected: int) -> np.ndarray | None:
    """RDKit physicochemical descriptors, cached. Standardised at use."""
    DESC_DIR.mkdir(parents=True, exist_ok=True)
    p = DESC_DIR / f"{name}.npy"
    if p.exists():
        d = np.load(p)
        return d if len(d) == n_expected else None
    sp = SMILES_DIR / f"{name}.txt"
    if not sp.exists():
        return None
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    names = [n for n, _ in Descriptors._descList]
    calc = [f for _, f in Descriptors._descList]
    rows = []
    for s in sp.read_text(encoding="utf-8").splitlines():
        m = Chem.MolFromSmiles(s)
        if m is None:
            rows.append([0.0] * len(calc))
            continue
        v = []
        for f in calc:
            try:
                x = float(f(m))
                v.append(x if np.isfinite(x) else 0.0)
            except Exception:  # noqa: BLE001
                v.append(0.0)
        rows.append(v)
    d = np.asarray(rows, dtype=float)
    np.save(p, d)
    return d if len(d) == n_expected else None


def build_kernels(ds, name) -> dict:
    out = {"fp": tanimoto(ds.X, ds.X)}
    e = EMB_DIR / f"{name}.npy"
    if e.exists():
        E = np.load(e)
        if len(E) == len(ds.y):
            out["jepa"] = cosine(E, E)
            out["fp_jepa"] = 0.5 * (out["fp"] + out["jepa"])
    D = descriptors(name, len(ds.y))
    if D is not None:
        s = D.std(axis=0)
        keep = s > 1e-8
        Z = (D[:, keep] - D[:, keep].mean(axis=0)) / s[keep]
        Z = np.clip(Z, -5, 5)                       # descriptors have wild tails
        out["desc"] = rbf(Z, Z)
    return out


def run(ds, K, seed) -> dict:
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau
    b = spec.batch_size
    si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
    si, pi = np.asarray(si, int), np.asarray(pi, int)
    labelled, remaining = list(si), pi.copy()
    sampled, covered = set(ds.families[si]), set(ds.families[si][is_hit[si]])
    gp = TanimotoGP()
    hits, fams = 0, set()
    acc = {k: [] for k in ("auroc", "prec_f", "prec_u", "tail", "pool",
                           "ex_u", "ex_all")}
    for r in range(spec.budget // b):
        if len(remaining) == 0:
            break
        tr = np.array(labelled, dtype=int)
        if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
            tr = tr[~ds.censored[tr]]
        gp.fit_k(K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
        mu, _ = gp.predict_k(K[np.ix_(remaining, tr)])
        unf = np.array([f not in sampled for f in ds.families[remaining]])
        hit = is_hit[remaining]
        order = np.argsort(-mu)
        if unf.sum() >= 20 and (~unf).sum() >= 20:
            acc["auroc"].append(auroc(mu, hit))
            acc["prec_f"].append(float(hit[order[~unf[order]][:b]].mean()))
            uo = order[unf[order]][:b]
            acc["prec_u"].append(float(hit[uo].mean()))
            k = max(5, int(0.05 * len(mu)))
            acc["tail"].append(float(unf[order[:k]].mean()))
            acc["pool"].append(float(unf.mean()))
            avail_u = min(b, int((hit & unf).sum()))
            if avail_u:
                acc["ex_u"].append(float(hit[uo].sum()) / avail_u)
            acc["ex_all"].append(float(hit[order[:b]].sum()) / min(b, max(int(hit.sum()), 1)))
        chosen = remaining[order[:b]]
        for g in chosen:
            sampled.add(ds.families[g])
        hits += int(is_hit[chosen].sum())
        fams |= set(ds.families[chosen][is_hit[chosen]]) - covered
        labelled.extend(int(x) for x in chosen)
        remaining = np.setdiff1d(remaining, chosen)
    out = dict(seed=seed, hits=hits, families=len(fams))
    for k, v in acc.items():
        out[k] = float(np.mean(v)) if v else np.nan
    return out


def one(name: str) -> str:
    ds = build_one(name)
    Ks = build_kernels(ds, name)
    rows = []
    for rep, K in Ks.items():
        for s in range(N_SEEDS):
            r = run(ds, K, s)
            rows.append({"dataset": name, "rep": rep, **r})
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    print(f"E13: 4 representations x {len(names)} datasets x {N_SEEDS} seeds, "
          f"{w} workers ({len(todo)} to run)", flush=True)
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    t0 = time.time()
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w,
                                    mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed({ex.submit(one, n): n for n in todo}):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    df.to_csv(ROOT / "artifacts" / "e13_representations.csv", index=False)
    print(f"\n{len(names)} datasets in {time.time() - t0:.0f}s")
    g = df.groupby("rep").mean(numeric_only=True)
    g["prec_ratio"] = g.prec_u / g.prec_f
    g["tail_vs_pool"] = g["tail"] / g["pool"]
    cols = ["hits", "families", "auroc", "prec_f", "prec_u", "prec_ratio",
            "tail_vs_pool", "ex_u"]
    print(g[cols].round(3).to_string())
    print("\n  H23: a rep that lifts AUROC but not prec_ratio has NOT addressed the bottleneck")


if __name__ == "__main__":
    main()
