"""MoleculeACE data layer.

Thirty curated ChEMBL bioactivity sets (molML/MoleculeACE), each assembled so
that activity cliffs are well represented. Used here for two purposes the
RetroDMTA campaigns cannot serve:

* **Breadth for the set-level claim.** RetroDMTA offers one campaign with enough
  chemical-family structure to measure complementarity. These sets are larger and
  more scaffold-diverse.
* **Activity-cliff stress.** The ``cliff_mol`` flag marks compounds belonging to
  an activity-cliff pair — a near neighbour with a large potency difference. This
  is the regime where a world model's imagined outcomes should become unreliable,
  which is exactly what the reliability estimator has to detect.

Caveats, carried deliberately:
* There is no registration date, so campaigns here use random seeding rather than
  the temporal seeding RetroDMTA allows. These are not historical projects.
* Endpoints are Ki or EC50 depending on the set and are never pooled across sets.
* Chemical families are *inferred* (see :mod:`trustmol.chem.families`), not
  assigned by the chemists who made the compounds.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

RAW_BASE = (
    "https://raw.githubusercontent.com/molML/MoleculeACE/main/MoleculeACE/Data/benchmark_data"
)

_USER_AGENT = "trustmol-research-client"

#: The 30 benchmark sets. Name encodes ChEMBL target id and endpoint.
DATASETS = (
    "CHEMBL1862_Ki", "CHEMBL1871_Ki", "CHEMBL2034_Ki", "CHEMBL2047_EC50",
    "CHEMBL204_Ki", "CHEMBL2147_Ki", "CHEMBL214_Ki", "CHEMBL218_EC50",
    "CHEMBL219_Ki", "CHEMBL228_Ki", "CHEMBL231_Ki", "CHEMBL233_Ki",
    "CHEMBL234_Ki", "CHEMBL235_EC50", "CHEMBL236_Ki", "CHEMBL237_EC50",
    "CHEMBL237_Ki", "CHEMBL238_Ki", "CHEMBL239_EC50", "CHEMBL244_Ki",
    "CHEMBL262_Ki", "CHEMBL264_Ki", "CHEMBL2835_Ki", "CHEMBL287_Ki",
    "CHEMBL2971_Ki", "CHEMBL3979_EC50", "CHEMBL4005_Ki", "CHEMBL4203_Ki",
    "CHEMBL4616_EC50", "CHEMBL4792_Ki",
)

#: Column holding potency on the molar log scale (pKi / pEC50).
POTENCY_COL = "y [pEC50/pKi]"


def _fetch(name: str, cache_dir: Path, force: bool = False) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / f"{name}.csv"
    if local.exists() and not force:
        return local.read_bytes()
    req = urllib.request.Request(
        f"{RAW_BASE}/{name}.csv", headers={"User-Agent": _USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310 - fixed https host
        payload = resp.read()
    local.write_bytes(payload)
    return payload


def load_dataset(
    name: str,
    cache_dir: Path | str = "data/raw/moleculeace",
    force_download: bool = False,
) -> pd.DataFrame:
    """Load one MoleculeACE set with a stable ``idx`` and normalised columns."""
    if name not in DATASETS:
        raise ValueError(f"unknown MoleculeACE set {name!r}")
    raw = _fetch(name, Path(cache_dir), force_download)
    df = pd.read_csv(io.BytesIO(raw))
    df = df.rename(columns={POTENCY_COL: "potency", "smiles": "SMILES"})
    df["endpoint"] = name.split("_")[-1]
    df["target"] = name
    df = df.loc[df["potency"].notna()].reset_index(drop=True)
    df["idx"] = range(len(df))
    return df


def download_all(
    cache_dir: Path | str = "data/raw/moleculeace", force: bool = False
) -> list[str]:
    """Fetch every set once. Returns the names fetched."""
    got = []
    for name in DATASETS:
        _fetch(name, Path(cache_dir), force)
        got.append(name)
    return got
