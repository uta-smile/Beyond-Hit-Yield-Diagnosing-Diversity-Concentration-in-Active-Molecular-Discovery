"""Resampling units for paired policy comparisons.

Three nested units of analysis, in increasing order of conservatism:

``seed``     every (dataset, seed) row is its own draw. WRONG. Seeds within a
             dataset share the pool, the families and the label distribution;
             only the initial 20 compounds differ. Treating them as independent
             understates every interval.
``dataset``  matched seeds are averaged within a dataset first, then datasets
             are resampled. Correct if the 34 datasets were independent.
``target``   datasets are resampled in protein clusters. The benchmark holds 34
             datasets over only 31 proteins: Factor Xa appears as both the
             RetroDMTA ``FXA`` campaign and ``CHEMBL244_Ki``, PPAR-delta as both
             ``PPARD`` and ``CHEMBL3979_EC50``, and kappa opioid as
             ``CHEMBL237_Ki`` and ``CHEMBL237_EC50``. Those pairs share a binding
             site, so their differences are not independent draws and a
             dataset-level bootstrap double-counts them.

``target`` is the unit this project reports. The others exist so the cost of
choosing wrongly stays measurable rather than asserted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_INVENTORY = ROOT / "artifacts" / "dataset_inventory.csv"


def target_map() -> dict[str, str]:
    """dataset name -> gene symbol of the protein it is measured against."""
    inv = pd.read_csv(_INVENTORY)
    return dict(zip(inv["dataset"], inv["gene"]))


def paired_by_dataset(df: pd.DataFrame, a: str, b: str, col: str) -> pd.Series:
    """One (a - b) difference per dataset, matched seeds averaged within it."""
    w = df.pivot_table(index=["dataset", "seed"], columns="cell", values=col)
    return (w[a] - w[b]).groupby(level=0).mean().dropna()


def clustered_bootstrap(
    diffs: pd.Series,
    clusters: dict[str, str] | None = None,
    n: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float, int]:
    """Percentile CI resampling whole protein clusters with replacement.

    ``diffs`` is indexed by dataset. Returns (mean, lo, hi, n_clusters). With
    ``clusters=None`` this reduces to the ordinary dataset bootstrap, which is
    what the comparison in :func:`report` needs.
    """
    rng = np.random.default_rng(seed)
    if clusters is None:
        groups = [np.array([v]) for v in diffs.to_numpy()]
    else:
        g: dict[str, list[float]] = {}
        for ds, v in diffs.items():
            g.setdefault(clusters.get(ds, ds), []).append(v)
        groups = [np.array(v) for v in g.values()]

    k = len(groups)
    # Resample clusters, then average over every dataset in the drawn clusters,
    # so a protein carrying two datasets contributes both or neither.
    boot = np.empty(n)
    for i in range(n):
        picks = rng.integers(0, k, k)
        boot[i] = np.concatenate([groups[j] for j in picks]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi), k
