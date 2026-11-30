"""Chemical family assignment.

Set-level utility rewards finding good compounds across *complementary* chemical
families. On RetroDMTA the families are given: the project chemists assigned a
SERIES_ID. On MoleculeACE no such label exists, so families must be inferred —
and the inference is a modelling choice that materially changes what the
set-level objective rewards.

Rather than pick a definition by taste, this module implements several and lets
them be scored against the chemist-assigned RetroDMTA series (see
``scripts/validate_family_definition.py``). The definition that best reproduces
real medicinal-chemistry series is the one used on MoleculeACE.

Definitions implemented
-----------------------
``murcko``         Bemis-Murcko scaffold: rings plus linkers, atom identity kept.
``murcko_generic`` Murcko framework: all atoms to carbon, all bonds to single.
                   Merges series that differ only by heteroatom substitution.
``butina``         Taylor-Butina clustering on ECFP4 Tanimoto distance at a
                   similarity cutoff. Granularity is tunable, unlike scaffolds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def mols_from_smiles(smiles: list[str]) -> list[Chem.Mol | None]:
    return [Chem.MolFromSmiles(s) for s in smiles]


def ecfp4(mols: list[Chem.Mol | None]):
    """ECFP4 bit vectors; ``None`` for unparseable molecules."""
    return [None if m is None else _MORGAN.GetFingerprint(m) for m in mols]


def murcko_families(smiles: list[str], generic: bool = False) -> list[str]:
    """Scaffold string per compound. Unparseable molecules get their own family."""
    out = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(f"UNPARSED_{i}")
            continue
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(m)
            if generic:
                scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
            key = Chem.MolToSmiles(scaf)
        except Exception:
            key = f"UNPARSED_{i}"
        # Acyclic compounds yield an empty scaffold; group them together.
        out.append(key if key else "ACYCLIC")
    return out


def butina_families(smiles: list[str], cutoff: float = 0.6) -> list[str]:
    """Taylor-Butina clusters at Tanimoto similarity ``cutoff``.

    ``cutoff`` is a *similarity* threshold: 0.6 means compounds at Tanimoto >= 0.6
    to a cluster centroid join that cluster. Higher cutoff -> more, tighter families.
    """
    mols = mols_from_smiles(smiles)
    fps = ecfp4(mols)
    valid = [i for i, f in enumerate(fps) if f is not None]
    vfps = [fps[i] for i in valid]

    # Condensed distance matrix, as Butina expects.
    dists: list[float] = []
    for i in range(1, len(vfps)):
        sims = DataStructs.BulkTanimotoSimilarity(vfps[i], vfps[:i])
        dists.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(
        dists, len(vfps), 1.0 - cutoff, isDistData=True, reordering=True
    )
    labels = [f"UNPARSED_{i}" for i in range(len(smiles))]
    for cid, members in enumerate(clusters):
        for local in members:
            labels[valid[local]] = f"BUTINA_{cid}"
    return labels


def assign(smiles: list[str], method: str, **kwargs) -> list[str]:
    if method == "murcko":
        return murcko_families(smiles, generic=False)
    if method == "murcko_generic":
        return murcko_families(smiles, generic=True)
    if method == "butina":
        return butina_families(smiles, **kwargs)
    raise ValueError(f"unknown family method {method!r}")


@dataclass(frozen=True)
class FamilyStats:
    n_families: int
    largest_frac: float
    singleton_frac: float
    effective_n: float  # inverse Simpson index: families weighted by size


def family_stats(labels: list[str]) -> FamilyStats:
    _, counts = np.unique(np.asarray(labels), return_counts=True)
    p = counts / counts.sum()
    return FamilyStats(
        n_families=len(counts),
        largest_frac=float(p.max()),
        singleton_frac=float((counts == 1).sum() / len(counts)),
        effective_n=float(1.0 / np.sum(p**2)),
    )
