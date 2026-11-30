"""RetroDMTA data layer.

Loads the four public retrospective lead-optimization campaigns released with
RetroDMTA (Sanofi-Public/RetroDMTA, master branch). Each campaign is a real
historical DMTA project: compounds carry a registration DATE, a medicinal-chemistry
SERIES_ID, a SMILES string, and one or more measured endpoints.

Design notes
------------
* The raw files are fetched once and cached under ``data/raw/``. Nothing here
  touches the network after the first successful download.
* ``DATE`` is what makes a *retrospective* campaign possible: a policy may only
  ever be scored on labels it actually paid for, and the historical ordering gives
  an honest "what the project really did" reference trajectory.
* ``SERIES_ID`` is the project's own chemical-family label. It is the natural
  grouping for set-level utility: it was assigned by the medicinal chemists who
  ran the campaign, not inferred post hoc by a clustering heuristic we chose.
"""

from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW_BASE = "https://raw.githubusercontent.com/Sanofi-Public/RetroDMTA/master"

TARGETS = ("FXA", "MMP8", "PPARD", "RENIN")

#: Primary potency endpoint for each campaign. These are *not* interchangeable
#: across targets (pKi vs pIC50 vs pEC50 measure different assays), so every
#: comparison in this project is within-target; we never pool them.
POTENCY_COLUMN = {
    "FXA": "pKi",
    "MMP8": "pIC50",
    "PPARD": "pEC50",
    "RENIN": "pIC50",
}

_USER_AGENT = "trustmol-research-client"


@dataclass(frozen=True)
class Blueprint:
    """RetroDMTA's per-project scoring sheet.

    ``trend`` is 'H' (higher is better) or 'V' (a value window is best).
    ``ltv`` / ``htv`` are the low and high threshold values; ``weight`` is the
    medicinal-chemistry importance the project assigned to that property.
    """

    properties: pd.DataFrame

    def weight_of(self, prop: str) -> float:
        row = self.properties.loc[self.properties["PROPERTIES"] == prop]
        if row.empty:
            raise KeyError(f"{prop!r} not in blueprint")
        return float(row["WEIGHT"].iloc[0])

    @property
    def property_names(self) -> list[str]:
        return list(self.properties["PROPERTIES"])


def _fetch(path: str, cache_dir: Path, force: bool = False) -> bytes:
    """Fetch ``path`` from the RetroDMTA repo, caching under ``cache_dir``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / path.replace("/", "__")
    if local.exists() and not force:
        return local.read_bytes()
    req = urllib.request.Request(
        f"{RAW_BASE}/{path}", headers={"User-Agent": _USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https host
        payload = resp.read()
    local.write_bytes(payload)
    return payload


def load_campaign(
    target: str,
    cache_dir: Path | str = "data/raw",
    force_download: bool = False,
) -> tuple[pd.DataFrame, Blueprint]:
    """Return the curated compound table and blueprint for one campaign.

    The returned frame is sorted by DATE and carries a stable integer ``idx``
    used everywhere downstream as the compound's identity in the candidate pool.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    cache_dir = Path(cache_dir)

    raw = _fetch(f"data/{target}/data.csv", cache_dir, force_download)
    df = pd.read_csv(io.BytesIO(raw))

    bp_raw = _fetch(f"data/{target}/blueprint.csv", cache_dir, force_download)
    blueprint = Blueprint(pd.read_csv(io.BytesIO(bp_raw)))

    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.sort_values(["DATE", "CPD_ID"], kind="stable").reset_index(drop=True)
    df["idx"] = range(len(df))
    df["SERIES_ID"] = df["SERIES_ID"].fillna("UNASSIGNED").astype(str)
    return df, blueprint


def load_config(
    cache_dir: Path | str = "data/raw", force_download: bool = False
) -> dict:
    """RetroDMTA's per-campaign start/end dates and timestep (in weeks)."""
    raw = _fetch("data/common/datasets_config.json", Path(cache_dir), force_download)
    return json.loads(raw)


def potency_frame(target: str, **kwargs) -> pd.DataFrame:
    """Compounds of ``target`` that carry a measured primary potency value.

    Single-objective view: this is the pool a potency-driven campaign can
    actually be scored against, because a compound with no recorded assay
    result cannot serve as a retrospective oracle label.
    """
    df, _ = load_campaign(target, **kwargs)
    col = POTENCY_COLUMN[target]
    out = df.loc[df[col].notna()].copy()
    out = out.rename(columns={col: "potency"})
    out["endpoint"] = col
    return out.reset_index(drop=True)
